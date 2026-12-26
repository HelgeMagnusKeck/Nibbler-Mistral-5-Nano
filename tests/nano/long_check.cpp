// long_check.cpp - nano_long: long contexts through kern/dsa. A synthetic prompt of N tokens (the golden prompt
// repeated) on a model slice with a DSA layer (blocks 0..3 by default; block 3 is the first DSA block), fed once as
// prompt chunks and once as a prompt of N - K tokens then K decode steps (with probes, then through the decode
// graph): the streams after every sublayer must have the same bits at each of the last K positions. Positions past
// 2,048 take the indexer's top-2048, so this checks the sparse path, prompt against decode.
// Then the conversation cache's snapshot (forward.h): the state at N - K kept, the slot fed past it, put back, and the
// K decode steps again: the last position's streams as B's; the snapshot and restore times.
// --mtp N (with the head): greedy continuation of the long prompt without and with N drafts, the same tokens.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 180 build\nanoeng\bin\nano_long.exe [--blocks 4] [--n 6000] [--k 16]
//      [--chunk 512] [--mtp N] [--mtp-hot K] [--gen 24] [--trunk8 1] [--router8 1] [--trunk4 1|groups] [--moe-host 1] [--moe-fused 0]
//      [--prompt-a8 1|2] [--a8-fused 0] [--trunk4-skip blocks] [--trunk4-file side file] [--prompt-moe4 1]
//      [--prompt-t4x2 1] [--speed R] [--speed-forms F,F,..] [--speed-lens L,L,..] [--drift-form F] [--moe-sparse 1] [--expert-s2 1]
//      [--engines E] [--dead-ab 1] [--kv8 1] [--prompt-dsa8 1] [--speed-pause S] [--experts-host-gib G]
//      [--speed-decode D] [--speed-split 1]
//      [--golden folder with an ids.json] [--text file;file] [--margin M] [--kl B] [--dump-logits F] [--ref-logits F]
//      [--ctx C] [--dump-route F] [--experts-cache-gib C]
// --dump-route F: only this: one prompt read of the first min(N, chunk) tokens with the router probe, and the routing of
// that chunk in every MoE layer written to F for nano_s2_test --route (int32: 'NRT1', layers, rows, ids [layers][rows][10]).
// --ctx C: the engine's context (ForwardOptions::max_context) at least C, as the server's (its default 131,072): the
// sizes that follow from it (kern/dsa's rows per prompt launch, the caches) as served, not fitted to N.
// --experts-host-gib G (with --expert-s2 1): G GiB of the least chosen routed experts' codes in pinned mapped host
// memory (weights.h PlanOptions::experts_host, lever 58): the same bits as without. --experts-cache-gib C: C GiB of GPU
// memory for copies of those in use (experts_cache, lever 60): the same bits again.
// --engines E: only this check (engines_check below): E engines opened one after the other in this process, the same bits
// (also the logits of the prompt's last row, which the prompt chunk computes itself). --dead-ab 1: the odd engines
// without the dead ends of prompt reads (Forward::dead_end false, lever 66), so engine 1 against engine 0 checks them.
// --moe-host 1: prompt chunks' routed experts the old way (host sort, two launches per expert); --moe-fused 0: the
// grouped path as two launches (w1, w2) instead of one kernel. Every form must give the same bits.
// --prompt-a8 1|2 (with --trunk8; forward.h prompt_a8): prompt chunks on int8 activation rows, so A's last K rows no
// longer have the bits of B's decode steps: A against B reports the streams' relative L2 per sublayer (all K positions
// and the worst one) and, with the head, per position the decode form's top-1 margin and KL(decode || prompt). On a
// prompt without repeats (--text files joined by ';', or --golden with an ids.json of at least N ids) it needs the same
// top-1 wherever the decode margin is at least --margin M (default 1.0 logit) and a mean KL below --kl B (default
// 0.02); on the default repeated prompt, which has bistable positions, only top-1 the same at 80 % of the positions and
// a mean KL below 0.5. A flip on a near-tie is the forms' expected difference (README "Prompt forms against decode steps").
// A slice without the head: the last sublayer within 10 %. C and D (decode steps after an int8 prompt) keep their
// same-bits checks. --dump-logits F writes B's logits of the last K positions; --ref-logits F compares A's and B's with
// them (e.g. a run without --trunk8, the BF16 trunk, as the reference). --a8-fused 0: the shared expert's w2 rows through
// bf16 and kern/prod's quantization instead of inside the activation (the same codes, so the same bits).
// --prompt-moe4 1 (forward.h prompt_moe4): prompt chunks' routed experts on two-term NVFP4 activation rows; like
// --prompt-a8, A against B then reports the drift instead of equal bits. --prompt-t4x2 1 (with --trunk4; forward.h
// prompt_t4x2): the prompt's NVFP4 block linears on two-term NVFP4 activation rows, the same kind of drift; --prompt-dsa8 1
// (with --kv8 1; forward.h prompt_dsa8), the prompt's attention in 8 bits, too.
// --moe-sparse 1 (forward.h moe_sparse) as well, without any prompt option: the prompt's routed w2 sums in f16
// tensor-core tiles, decode's in fixed f32 chains (lever 89), so a few bf16 outputs per layer round differently.
// --speed R: at the end, 4 R prompt reads of N - K tokens in this process, in the order A B B A, A with the prompt
// options above off (Forward::t4x2, moe4 false), B with those given on (the GPU's clock drifts between processes by
// more than the difference). --speed-forms F,F,..: one read per entry instead, F = 1 (t4x2) + 2 (moe4) + 4 (with
// --moe-sparse 1: h as A4 rows and w2 on them, Forward::w2a4; without 4 h f16) + 8 (with 4: w1 on Qwen's 128 x 32 tiles,
// Forward::w1wide false) + 16 (the quantization passes of lin() instead of the rows' producers writing the codes,
// Forward::qfuse false) + 32 (no L2 prefetch before the PDL wait in kern/prod's products: kern::place::set_prefetch(0))
// + 64 (prompt_a8 2's 2-chain products on the older kI8G tiles instead of the TMA tiles: kern::prod8g_tma_select(0))
// + 128 (with prompt_a8 2: lin()'s int8 quantization passes in front of the K8 products the stream reads feed instead
// of the reads writing the codes, lever 67's part of qfuse alone: Forward::qread8 false) + 256 (no dead ends of
// prompt reads: Forward::dead_end false) + 512 (with 4 and without 8: w1's requantization at each job's end instead
// of inside the next job, Forward::w1defer false) + 1024 (with prompt_a8 2: lin()'s int8 passes in front of GDP wo
// and DSA wo instead of the GDP core and the attention writing the codes, Forward::qcore8 false) + 2048 (kern/dsa
// prompt launches with the whole context as ctx_cap, as before lever 26: Forward::dsa_cap false) + 4096 (kern/dsa
// prompt launches in the score budget's pieces on its own scratch, as before lever 26: Forward::dsa_big false) + 8192
// (the routed branch of a prompt chunk after the mixer and the shared expert instead of beside them, as before lever
// 57b: Forward::prompt_side false) + 16384 (with prompt_t4x2: lin()'s A4 pass in front of DSA wo instead of the attention
// writing the A4 rows, lever 47: Forward::qcore4 false) + 32768 (with prompt_t4x2: lin()'s A4 pass in front of GDP wo
// instead of the follower beside the GDP core, lever 47's GDP half: Forward::qgdp4 false) + 65536 (no prompt chunk
// as a graph, lever 94: Forward::prompt_graph_rows 0) + 131072 (every chunk as a graph) + 262144 (with --router8 1 and
// --prompt-a8 2: router and latent down on bf16 rows, lever 24: Forward::short8 false)
// + 524288 (with prompt_gdpc: the GDP cores' scan instead of the chunked form, lever 76: Forward::gdpc_rows 0)
// + 1048576 (with prompt_dsa8: the exact attention, Forward::dsa8 false), e.g. 0,1,3,3,1,0 or 3,35,35,3; the mean per form.
// --speed-lens L,L,..: read i is L[i mod count] tokens long instead of N - K (at most N - K), e.g. 4096,8192 with
// --speed-forms 6,6,6,6: 4K and 8K reads in turns in one process (with NIBBLER_NANO_PROF_ROWS=1 each label's GPU time
// per chunk size, src/nano README "Fixed costs of short reads"). --speed-pause S: S seconds idle before reads 1, 3,
// 5, .. (the others follow at once; the App's benchmark waits 30 s between reads: what an idle GPU costs a read).
// --speed-decode D: reads 0, 2, 4, .. go on with D decode steps, so reads 1, 3, .. follow decode steps as the App's
// first read follows its writing tests (what decode steps cost the next read).
// --speed-split 1: each read of --speed-forms as one run() per chunk (the same chunks, logits only in the last), each
// chunk timed on its own: the mean time per form of the chunk at positions 0, chunk, 2 chunk, .. (lever 57b).
// --prompt-gdpc 1 (forward.h prompt_gdpc): prompt chunks' GDP cores in chunks on tensor cores; the same kind of drift.
// --drift-form F: sections A to D with that form (bits 1, 2, 4, 16, 16384, 32768 and 524288 as above; default: the options as
// given).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/json/json.h"
#include "src/kern/gdp/gdp.h"
#include "src/kern/prod/k8.h"
#include "src/kern/prod/place.cuh"
#include "src/nano/dims.h"
#include "src/nano/forward.h"
#include "src/nano/generate.h"
#include "src/nano/weights.h"
#include "src/text/tokenizer.h"

using namespace fp4;

// The folder separator of the golden dump's paths.
#ifdef _WIN32
#define FP4_SEP "\\"
#else
#define FP4_SEP "/"
#endif

namespace {

// --engines E: E engines one after the other in this process (plan, arena, load, Forward::create, all freed before the
// next), each straight after its start: a prompt of N - K tokens, K decode steps through the graph (greedy tokens on
// the device), then with --mtp a greedy MTP continuation; every engine must give engine 0's bits. A second engine in a
// process is what the server's retry of a failed start opens; writes the start left queued on the legacy stream would
// show here (src/nano README "Start-up writes behind the engine's back").
int engines_check(const std::string& models, const nano::PlanOptions& po, const nano::ForwardOptions& fo, const std::vector<int32_t>& ids,
                  int N, int K, int mtp, int gen, int engines, bool dead_ab) {
    const size_t RS = static_cast<size_t>(nano::kStreams) * nano::kDim;
    auto fnv = [](uint64_t h, const void* p, size_t bytes) {
        for (size_t i = 0; i < bytes; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
        return h;
    };
    struct Out {
        uint64_t streams = 0, logits = 0, tokens = 0, drafts = 0, mtp_tokens = 0, prompt_logits = 0;
        int drafted = 0, accepted = 0;
    };
    std::vector<Out> out;
    bool ok = true;
    for (int e = 0; e < engines; ++e) {
        auto plan = nano::make_plan(models, po);
        if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
        auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
        if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
        auto stream = gpu::Stream::create();
        if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
        auto wr = nano::load(std::move(*plan), **arena, stream->get());
        if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
        auto fr = nano::Forward::create(**wr, **arena, fo, stream->get());
        if (!fr) return std::printf("FAIL %s\n", fr.error().message.c_str()), 1;
        nano::Forward& F = **fr;
        F.graphs = true;
        if (dead_ab) F.dead_end = e % 2 == 0;   // --dead-ab 1: odd engines without the dead ends (forward.h dead_end)
        const bool head = (*wr)->has_head();
        Out o;
        // no legacy-stream call before the steps: what the start queued there must already be in place
        if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
        if (auto r = F.run(std::span<const int32_t>(ids.data(), static_cast<size_t>(N - K)), 1); !r)
            return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
        if (head) {   // the prompt's last row: its logits come from the prompt chunk itself (the dead end's kept row)
            std::vector<float> lg(static_cast<size_t>(nano::kVocab));
            if (cudaMemcpy(lg.data(), F.logits(), lg.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return std::printf("FAIL logits copy\n"), 1;
            o.prompt_logits = fnv(1469598103934665603ull, lg.data(), lg.size() * 4);
        }
        std::vector<int32_t> tok(static_cast<size_t>(K), -1);
        for (int i = N - K; i < N; ++i) {
            if (auto r = F.run(std::span<const int32_t>(&ids[static_cast<size_t>(i)], 1), 1); !r)
                return std::printf("FAIL graph step at %d: %s\n", i, r.error().message.c_str()), 1;
            if (head)
                if (auto r = F.argmax(std::span<int32_t>(&tok[static_cast<size_t>(i - (N - K))], 1)); !r)
                    return std::printf("FAIL argmax: %s\n", r.error().message.c_str()), 1;
        }
        std::vector<uint16_t> st(RS);
        if (cudaMemcpy(st.data(), F.streams(), RS * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return std::printf("FAIL streams copy\n"), 1;
        o.streams = fnv(1469598103934665603ull, st.data(), st.size() * 2);
        o.tokens = fnv(1469598103934665603ull, tok.data(), tok.size() * 4);
        if (head) {
            std::vector<float> lg(static_cast<size_t>(nano::kVocab));
            if (cudaMemcpy(lg.data(), F.logits(), lg.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return std::printf("FAIL logits copy\n"), 1;
            o.logits = fnv(1469598103934665603ull, lg.data(), lg.size() * 4);
        }
        if (mtp > 0) {   // the head's drafts after the last step and its logits (over the hot ids: their rows gathered at create)
            std::vector<int32_t> d(static_cast<size_t>(mtp), -1);
            const int slot = 0;
            if (auto r = F.draft(std::span<const int>(&slot, 1), std::span<const int32_t>(&tok[static_cast<size_t>(K - 1)], 1), mtp, d); !r)
                return std::printf("FAIL draft: %s\n", r.error().message.c_str()), 1;
            const size_t cols = F.mtp_hot() > 0 ? static_cast<size_t>(F.mtp_hot()) : static_cast<size_t>(nano::kVocab);
            std::vector<float> dl(cols);
            if (cudaMemcpy(dl.data(), F.logits(), dl.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return std::printf("FAIL logits copy\n"), 1;
            o.drafts = fnv(fnv(1469598103934665603ull, d.data(), d.size() * 4), dl.data(), dl.size() * 4);
        }
        if (mtp > 0) {
            nano::GenOptions go;
            go.n = gen;
            go.sp.temperature = 0.0f;
            go.stop = false;
            go.mtp = mtp;
            nano::GenStats gs;
            auto g = nano::generate(F, 0, ids, go, &gs);
            if (!g) return std::printf("FAIL generate: %s\n", g.error().message.c_str()), 1;
            o.mtp_tokens = fnv(1469598103934665603ull, g->data(), g->size() * 4);
            o.drafted = gs.drafted, o.accepted = gs.accepted;
        }
        const std::string hx = (*wr)->stats.host_experts ? std::format(", {} experts in host memory", (*wr)->stats.host_experts) : std::string();
        std::printf("engine %d (loaded in %.1f s, mtp hot ids %d%s%s): prompt logits %016llx; %d decode steps after %d prompt tokens: streams "
                    "%016llx, logits %016llx, tokens %016llx",
                    e, (*wr)->stats.total_s, F.mtp_hot(), F.dead_end ? "" : ", no dead ends", hx.c_str(), static_cast<unsigned long long>(o.prompt_logits), K,
                    N - K, static_cast<unsigned long long>(o.streams), static_cast<unsigned long long>(o.logits),
                    static_cast<unsigned long long>(o.tokens));
        if (mtp > 0)
            std::printf("; drafts and their logits %016llx; mtp %d continuation of %d: tokens %016llx, %d of %d drafts kept",
                        static_cast<unsigned long long>(o.drafts), mtp, gen, static_cast<unsigned long long>(o.mtp_tokens),
                        o.accepted, o.drafted);
        const bool same = out.empty() || (o.streams == out[0].streams && o.logits == out[0].logits && o.tokens == out[0].tokens && o.drafts == out[0].drafts &&
                                          o.mtp_tokens == out[0].mtp_tokens && o.drafted == out[0].drafted && o.accepted == out[0].accepted &&
                                          o.prompt_logits == out[0].prompt_logits);
        std::printf("%s\n", out.empty() ? "" : same ? " - the same as engine 0" : " - DIFFERS from engine 0");
        if (const int places = (*wr)->stats.cache_places; places > 0) {
            auto cc = F.expert_cache_counts();
            if (!cc) return std::printf("FAIL %s\n", cc.error().message.c_str()), 1;
            std::printf("  experts_cache, %d places: decode steps used %llu host experts, %llu brought, %llu read in host memory; prompt "
                        "chunks %llu, %llu, %llu\n",
                        places, cc->used[0], cc->brought[0], cc->in_place[0], cc->used[1], cc->brought[1], cc->in_place[1]);
        }
        ok = ok && same;
        out.push_back(o);
    }
    std::printf("%d engines in one process: %s\n%s\n", engines, ok ? "the same bits" : "DIFFER", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

std::string read_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::string s;
    char buf[65536];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
    std::fclose(f);
    return s;
}

// One logits row as log-probabilities' pieces: its largest value, log of the softmax denominator, top-1 and the margin of
// top-1 over the second id.
struct RowLp {
    double lz = 0;   // log sum exp
    int top = -1;
    double margin = 0;
};
RowLp row_lp(const float* l, size_t V) {
    double m = -1e30, m2 = -1e30;
    int top = 0;
    for (size_t v = 0; v < V; ++v)
        if (l[v] > m) m2 = m, m = l[v], top = static_cast<int>(v);
        else if (l[v] > m2) m2 = l[v];
    double z = 0;
    for (size_t v = 0; v < V; ++v) z += std::exp(l[v] - m);
    return {std::log(z) + m, top, m - m2};
}
// KL(p || q) of two logits rows.
double row_kl(const float* lp, const RowLp& p, const float* lq, const RowLp& q, size_t V) {
    double kl = 0;
    for (size_t v = 0; v < V; ++v) {
        const double a = lp[v] - p.lz, b = lq[v] - q.lz;
        kl += std::exp(a) * (a - b);
    }
    return kl;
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
    int router8 = 0, prompt_a8 = 0, a8_fused = 1, moe4 = 0, speed = 0, t4x2 = 0, moe_sparse = 0, expert_s2 = 0, gdpc = 0, dsa8 = 0;
    double experts_host_gib = 0;   // --experts-host-gib
    std::vector<int> forms;   // --speed-forms
    int drift_form = -1;      // --drift-form
    int engines = 0;          // --engines
    int dead_ab = 0;          // --dead-ab
    double experts_cache_gib = 0;   // --experts-cache-gib
    std::vector<int> lens;    // --speed-lens
    double pause_s = 0;       // --speed-pause
    int dec_steps = 0;        // --speed-decode
    int split = 0;            // --speed-split
    int kv8 = 0;              // --kv8
    int ctx = 0;              // --ctx
    std::string dump_logits, ref_logits;   // --dump-logits, --ref-logits
    std::string text_files;                // --text
    std::string dump_route;                // --dump-route
    double margin_min = 1.0, kl_bound = 0.02;   // --margin, --kl (the prompt forms' check, see below)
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
        else if (a == "--router8") router8 = std::atoi(argv[++i]);   // with --trunk8 1: the gates as K8 (weights.h)
        else if (a == "--trunk4") trunk4 = nano::parse_trunk4(argv[++i]);
        else if (a == "--trunk4-skip") trunk4_skip = nano::parse_blocks(argv[++i]);
        else if (a == "--trunk4-file") trunk4_file = argv[++i];
        else if (a == "--moe-host") moe_host = std::atoi(argv[++i]);
        else if (a == "--moe-fused") moe_fused = std::atoi(argv[++i]);
        else if (a == "--prompt-a8") prompt_a8 = std::atoi(argv[++i]);
        else if (a == "--a8-fused") a8_fused = std::atoi(argv[++i]);
        else if (a == "--prompt-moe4") moe4 = std::atoi(argv[++i]);
        else if (a == "--prompt-dsa8") dsa8 = std::atoi(argv[++i]);
        else if (a == "--speed") speed = std::atoi(argv[++i]);
        else if (a == "--prompt-t4x2") t4x2 = std::atoi(argv[++i]);
        else if (a == "--prompt-gdpc") gdpc = std::atoi(argv[++i]);
        else if (a == "--moe-sparse") moe_sparse = std::atoi(argv[++i]);
        else if (a == "--expert-s2") expert_s2 = std::atoi(argv[++i]);   // with --moe-sparse 1: 2-bit expert scales (lever 61)
        else if (a == "--experts-host-gib") experts_host_gib = std::atof(argv[++i]);
        else if (a == "--experts-cache-gib") experts_cache_gib = std::atof(argv[++i]);
        else if (a == "--drift-form") drift_form = std::atoi(argv[++i]);
        else if (a == "--engines") engines = std::atoi(argv[++i]);
        else if (a == "--dead-ab") dead_ab = std::atoi(argv[++i]);
        else if (a == "--speed-lens")
            for (const char* q = argv[++i]; *q;) {
                lens.push_back(std::atoi(q));
                while (*q && *q != ',') ++q;
                if (*q == ',') ++q;
            }
        else if (a == "--kv8") kv8 = std::atoi(argv[++i]);
        else if (a == "--ctx") ctx = std::atoi(argv[++i]);
        else if (a == "--speed-pause") pause_s = std::atof(argv[++i]);
        else if (a == "--speed-decode") dec_steps = std::atoi(argv[++i]);
        else if (a == "--speed-split") split = std::atoi(argv[++i]);
        else if (a == "--dump-logits") dump_logits = argv[++i];
        else if (a == "--text") text_files = argv[++i];
        else if (a == "--dump-route") dump_route = argv[++i];
        else if (a == "--ref-logits") ref_logits = argv[++i];
        else if (a == "--margin") margin_min = std::atof(argv[++i]);
        else if (a == "--kl") kl_bound = std::atof(argv[++i]);
        else if (a == "--speed-forms")
            for (const char* q = argv[++i]; *q;) {
                forms.push_back(std::atoi(q));
                while (*q && *q != ',') ++q;
                if (*q == ',') ++q;
            }
    }
    // prompt rows without decode's bits
    const bool a8 = prompt_a8 > 0 || moe4 != 0 || (t4x2 != 0 && trunk4 != 0) || moe_sparse != 0 || gdpc != 0 || dsa8 != 0;
    if (K < 1 || K >= N) return std::printf("FAIL --k %d with --n %d\n", K, N), 1;
    if (trunk4 < 0) return std::printf("FAIL --trunk4: groups are gdp, dsa, dense, shared, latent, mtp (or 1 / all)\n"), 1;
    if (trunk4_skip < 0) return std::printf("FAIL --trunk4-skip: block numbers 0..39 and ranges joined by commas\n"), 1;
    std::vector<int32_t> base;
    if (!text_files.empty()) {   // --text: real text, BOS + the files' tokens (repeated only if shorter than N)
        text::Tokenizer tok;
        std::string terr, all;
        if (!tok.load(models, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
        for (size_t a = 0; a < text_files.size();) {
            size_t b = text_files.find(';', a);
            if (b == std::string::npos) b = text_files.size();
            const std::string path = text_files.substr(a, b - a), t = read_file(path);
            if (t.empty()) return std::printf("FAIL cannot read %s\n", path.c_str()), 1;
            for (char c : t)
                if (c != '\r') all += c;
            a = b + 1;
        }
        base.push_back(tok.special_id("<s>"));
        tok.encode(all, base);
    } else {
        const std::string itext = read_file(golden + FP4_SEP "ids.json");
        json::Document idj;
        if (itext.empty() || !idj.parse(itext)) return std::printf("FAIL cannot read %s\\ids.json\n", golden.c_str()), 1;
        for (const json::Value& v : idj.root()["ids"].items()) base.push_back(static_cast<int32_t>(v.as_int64()));
    }
    if (base.empty() || base[0] < 0) return std::printf("FAIL no ids\n"), 1;
    std::vector<int32_t> ids(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) ids[static_cast<size_t>(i)] = base[static_cast<size_t>(i) % base.size()];

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    nano::PlanOptions po;
    po.end_block = blocks, po.head = mtp > 0 ? 1 : -1, po.mtp = mtp > 0, po.trunk8 = trunk8 != 0, po.router8 = trunk8 && router8;
    po.trunk4 = static_cast<unsigned>(trunk4);
    po.trunk4_skip = static_cast<uint64_t>(trunk4_skip), po.trunk4_file = trunk4_file;
    po.moe_sparse = moe_sparse != 0;
    po.expert_s2 = expert_s2 != 0;
    po.experts_host = static_cast<uint64_t>(std::max(0.0, experts_host_gib) * 1073741824.0);
    po.experts_cache = static_cast<uint64_t>(std::max(0.0, experts_cache_gib) * 1073741824.0);
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fo;
    fo.max_chunk = chunk;
    const bool want_lg = a8 || !dump_logits.empty() || !ref_logits.empty();   // the last K positions' logits of A and B
    fo.max_logit_rows = want_lg ? K : 1;
    fo.prompt_a8 = prompt_a8;
    fo.prompt_moe4 = moe4 != 0;
    fo.prompt_dsa8 = dsa8 != 0;
    fo.prompt_t4x2 = t4x2 != 0 && trunk4 != 0;
    fo.prompt_gdpc = gdpc != 0;
    fo.max_context = std::max(N + gen + 8, ctx);
    fo.mtp = mtp;
    fo.mtp_hot = mtp_hot;
    fo.snapshots = 1;
    fo.moe_host = moe_host != 0;
    fo.moe_sparse = moe_sparse != 0;
    fo.kv8 = kv8 != 0;
    if (engines > 0) return engines_check(models, po, fo, ids, N, K, mtp, gen, engines, dead_ab != 0);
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
        F.qcore4 = (drift_form & 16384) == 0;
        F.qgdp4 = (drift_form & 32768) == 0;
        if (drift_form & 524288) F.gdpc_rows = 0;
        std::printf("sections A to D: NVFP4 linears on %s rows, %s experts%s (--drift-form %d)\n", F.t4x2 && fo.prompt_t4x2 ? "A4" : "f16",
                    F.moe4 && fo.prompt_moe4 ? "A4" : "A16", F.moe4 && fo.prompt_moe4 && fo.moe_sparse ? F.w2a4 ? ", h A4" : ", h f16" : "",
                    drift_form);
    }
    std::printf("blocks 0..%d loaded in %.1f s; GPU arena %.2f GiB; context %d, caches %zu bytes per token; prompt %d tokens "
                "(%zu %s ids%s), chunk %d; prompt experts %s%s; trunk8 %d%s, prompt_a8 %d%s%s\n",
                W.end_block() - 1, W.stats.total_s, (*arena)->device_used() / 1073741824.0, fo.max_context,
                nano::Forward::cache_bytes_per_token(fo), N, base.size(), text_files.empty() ? "golden" : "text",
                static_cast<int>(base.size()) < N ? " repeated" : "", chunk,
                moe_host ? "host-sorted" : moe_fused ? "grouped, one kernel" : "grouped, two launches",
                moe4 ? " on two-term FP4 rows (prompt_moe4)" : "", trunk8, po.router8 ? " + router8" : "", prompt_a8,
                prompt_a8 > 0 ? prompt_a8 == 2 ? " (scale per 32 values)" : " (scale per row)" : "",
                fo.prompt_t4x2 ? "; NVFP4 linears on two-term FP4 rows (prompt_t4x2)" : "");
    if (gdpc) std::printf("  GDP cores in chunks from %d rows on (prompt_gdpc)\n", F.gdpc_rows);
    if (a8 && a8_fused == 0) std::printf("  shared w2 rows: bf16, then kern/prod's quantization (--a8-fused 0)\n");
    if (!dump_route.empty()) {   // --dump-route: the first chunk's routing in every MoE layer, then done
        const int R = std::min(N, chunk), L = nano::kMoeLayers, E = nano::kExpertsPerToken;
        std::vector<int32_t> rt(static_cast<size_t>(L) * R * E, -1);
        F.probe.router = [&](int moe, int p0, int n, const int32_t* rid, const float*) {
            if (moe < 0 || moe >= L || p0 != 0) return;
            std::memcpy(rt.data() + static_cast<size_t>(moe) * R * E, rid, sizeof(int32_t) * static_cast<size_t>(std::min(n, R)) * E);
        };
        if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
        if (auto r = F.run(std::vector<int32_t>(ids.begin(), ids.begin() + R), 1); !r) return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
        F.probe = {};
        const size_t unset = static_cast<size_t>(std::count(rt.begin(), rt.end(), -1));
        FILE* f = std::fopen(dump_route.c_str(), "wb");
        const int32_t hdr[3] = {0x3154524E, L, R};
        const bool wrote = f && std::fwrite(hdr, 4, 3, f) == 3 && std::fwrite(rt.data(), 4, rt.size(), f) == rt.size();
        if (f) std::fclose(f);
        std::printf("routing of %d rows in %d MoE layers -> %s: %s, %zu ids unset\n", R, L, dump_route.c_str(), wrote ? "written" : "NOT written", unset);
        const bool ok = wrote && unset == 0;
        std::printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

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
    const bool lgs = want_lg && W.has_head();
    if ((!dump_logits.empty() || !ref_logits.empty()) && !W.has_head()) return std::printf("FAIL --dump-logits / --ref-logits need the head (--blocks 40 or --mtp)\n"), 1;
    std::vector<int32_t> a_top(static_cast<size_t>(K), -1), b_top(static_cast<size_t>(K), -1);
    const size_t V = static_cast<size_t>(nano::kVocab);
    std::vector<float> a_lg, b_lg;   // top1: the logits of the last K positions, A's prompt rows and B's decode steps
    if (lgs) a_lg.resize(static_cast<size_t>(K) * V), b_lg.resize(static_cast<size_t>(K) * V);
    auto t0 = clk::now();
    if (auto r = F.run(ids, lgs ? K : 1); !r) return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
    const double a_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    if (lgs) {
        if (auto r = F.argmax(a_top); !r) return std::printf("FAIL argmax: %s\n", r.error().message.c_str()), 1;
        if (F.logit_rows() != K || cudaMemcpy(a_lg.data(), F.logits(), a_lg.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return std::printf("FAIL A's logits (%d rows kept)\n", F.logit_rows()), 1;
    }
    // B: N - K in chunks, then K decode steps
    form = 1;
    if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
    if (auto r = F.run(std::span<const int32_t>(ids.data(), static_cast<size_t>(N - K)), 1); !r)
        return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
    for (int i = N - K; i < N; ++i) {
        if (auto r = F.run(std::span<const int32_t>(&ids[static_cast<size_t>(i)], 1), 1); !r)
            return std::printf("FAIL decode step at %d: %s\n", i, r.error().message.c_str()), 1;
        if (lgs) {
            if (auto r = F.argmax(std::span<int32_t>(&b_top[static_cast<size_t>(i - (N - K))], 1)); !r)
                return std::printf("FAIL argmax: %s\n", r.error().message.c_str()), 1;
            if (cudaMemcpy(b_lg.data() + static_cast<size_t>(i - (N - K)) * V, F.logits(), V * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                return std::printf("FAIL B's logits\n"), 1;
        }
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
            double num = 0, den = 0, worst = 0;
            int worst_p = 0;
            for (int p = 0; p < K; ++p) {
                double pn = 0, pd = 0;
                for (size_t i = static_cast<size_t>(p) * RS; i < static_cast<size_t>(p + 1) * RS; ++i) {
                    const double a = bf(va[i]), b = bf(it->second[i]);
                    pn += (a - b) * (a - b), pd += b * b;
                }
                num += pn, den += pd;
                const double pr = pd > 0 ? std::sqrt(pn / pd) : std::sqrt(pn);
                if (pr > worst) worst = pr, worst_p = N - K + p;
            }
            last_rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
            std::printf("  sublayer %2d %c: streams relative L2 %.2e over the last %d positions (worst position %d: %.2e)\n", sub,
                        W.config.pattern[static_cast<size_t>(sub)], last_rel, K, worst_p, worst);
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
        // The prompt forms quantize activations the decode form keeps in BF16, so a position's logits move a little and a
        // near-tie can flip. On a prompt that does not repeat (--text, or an ids.json of N ids and more) the check: every
        // position where the decode form's top-1 leads its second id by at least --margin (default 1.0 logit) keeps its
        // top-1, and the mean KL(decode || prompt) stays below --kl (default 0.02). The default prompt, the golden ids
        // repeated, has bistable positions (the model torn between repeating and answering), where even the BF16 trunk and
        // the K8 decode form disagree at p 0.8 and a top-1 margin of 3 flips: there only a gross-error bound, top-1 the same
        // at 80 % of the positions and a mean KL below 0.5 (README "Prompt forms against decode steps").
        const bool repeated = static_cast<int>(base.size()) < N;
        int agree = 0, firm = 0, firm_agree = 0;
        double kl_sum = 0, kl_max = 0;
        for (int p = 0; p < K; ++p) {
            const float* la = a_lg.data() + static_cast<size_t>(p) * V;
            const float* lb = b_lg.data() + static_cast<size_t>(p) * V;
            const RowLp ra = row_lp(la, V), rb = row_lp(lb, V);
            const int at = a_top[static_cast<size_t>(p)], bt = b_top[static_cast<size_t>(p)];
            double dmax = 0, d2 = 0;
            for (size_t v = 0; v < V; ++v) {
                const double d = static_cast<double>(la[v]) - lb[v];
                dmax = std::max(dmax, std::fabs(d)), d2 += d * d;
            }
            const double kl = row_kl(lb, rb, la, ra, V);
            kl_sum += kl, kl_max = std::max(kl_max, kl);
            agree += at == bt;
            if (rb.margin >= margin_min) ++firm, firm_agree += at == bt;
            std::printf("  position %d: decode top-1 %d (p %.3f, margin %.3f), prompt top-1 %d (p %.3f)%s; KL(decode || prompt) %.5f, "
                        "logits rms diff %.3f, largest %.3f\n",
                        N - K + p, bt, std::exp(lb[bt] - rb.lz), rb.margin, at, std::exp(la[at] - ra.lz),
                        at == bt ? "" : rb.margin >= margin_min ? " FLIPPED past the margin" : " flipped (near-tie)", kl,
                        std::sqrt(d2 / static_cast<double>(V)), dmax);
        }
        const double kl_mean = kl_sum / K;
        const bool lg_ok = repeated ? agree * 5 >= K * 4 && kl_mean < 0.5 : firm_agree == firm && kl_mean < kl_bound;
        std::printf("prompt forms vs decode steps: last sublayer's streams %.2e apart; top-1 the same at %d of %d positions, at %d of the %d "
                    "with a decode margin >= %.2f; mean KL(decode || prompt) %.5f, largest %.5f\n",
                    last_rel, agree, K, firm_agree, firm, margin_min, kl_mean, kl_max);
        if (repeated)
            std::printf("  repeated prompt (bistable positions): gross-error bound, top-1 the same at >= 80 %% of the positions and mean KL < 0.5: %s\n",
                        lg_ok ? "within" : "BEYOND");
        else
            std::printf("  prompt without repeats: top-1 the same wherever the decode margin >= %.2f, mean KL < %.3f: %s\n", margin_min, kl_bound,
                        lg_ok ? "within" : "BEYOND");
        ok = ok && lg_ok;
    } else {
        std::printf("prompt forms vs decode steps: last sublayer's streams %.2e apart (bound 1e-1; no head here)\n", last_rel);
        ok = ok && last_rel < 0.1;
    }

    // --dump-logits F: B's logits of the last K positions (f32 [K][vocab]) to F, as a reference for another run of the
    // same prompt (e.g. the BF16 trunk: no --trunk8). --ref-logits F: A's and B's logits against those of F.
    if (lgs && !dump_logits.empty()) {
        std::FILE* f = std::fopen(dump_logits.c_str(), "wb");
        if (!f || std::fwrite(b_lg.data(), 4, b_lg.size(), f) != b_lg.size()) return std::printf("FAIL cannot write %s\n", dump_logits.c_str()), 1;
        std::fclose(f);
        std::printf("decode steps' logits of positions %d..%d written to %s\n", N - K, N - 1, dump_logits.c_str());
    }
    if (lgs && !ref_logits.empty()) {
        std::vector<float> rl(static_cast<size_t>(K) * V);
        std::FILE* f = std::fopen(ref_logits.c_str(), "rb");
        if (!f || std::fread(rl.data(), 4, rl.size(), f) != rl.size()) return std::printf("FAIL cannot read %zu logits from %s\n", rl.size(), ref_logits.c_str()), 1;
        std::fclose(f);
        double ka = 0, kb = 0;
        int ta = 0, tb = 0;
        for (int p = 0; p < K; ++p) {
            const float* lr = rl.data() + static_cast<size_t>(p) * V;
            const float* la = a_lg.data() + static_cast<size_t>(p) * V;
            const float* lb = b_lg.data() + static_cast<size_t>(p) * V;
            const RowLp rr = row_lp(lr, V), ra = row_lp(la, V), rb = row_lp(lb, V);
            const double kla = row_kl(lr, rr, la, ra, V), klb = row_kl(lr, rr, lb, rb, V);
            ka += kla, kb += klb, ta += ra.top == rr.top, tb += rb.top == rr.top;
            std::printf("  position %d: reference top-1 %d (p %.3f, margin %.3f); prompt %d (p of it %.3f), KL(ref || prompt) %.5f; decode %d "
                        "(p of it %.3f), KL(ref || decode) %.5f\n",
                        N - K + p, rr.top, std::exp(lr[rr.top] - rr.lz), rr.margin, ra.top, std::exp(la[ra.top] - ra.lz), kla, rb.top,
                        std::exp(lb[rb.top] - rb.lz), klb);
        }
        std::printf("against the reference %s: prompt rows mean KL %.5f, top-1 %d of %d; decode steps mean KL %.5f, top-1 %d of %d\n",
                    ref_logits.c_str(), ka / K, ta, K, kb / K, tb, K);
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

    // S: with prompt_gdpc, the GDP states after the first N - K rows, read with the scan, then with the chunked form, and
    // the K decode steps after each read (the drift the option adds to what is written after a read; with --ref-logits
    // also each against the reference). The first GDP layer gets equal inputs in both (the kernel's own error on the real
    // weights); the later ones' inputs already differ.
    if (gdpc) {
        const int keep = F.gdpc_rows;
        const size_t lf = gdp::kStateFloats, hf = static_cast<size_t>(gdp::kDv) * gdp::kDk;
        std::vector<float> s[2], lg[2];
        for (int f = 0; f < 2; ++f) {
            F.gdpc_rows = f ? std::max(keep, 1) : 0;
            if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
            if (auto r = F.run(std::span<const int32_t>(ids.data(), static_cast<size_t>(N - K)), 1); !r)
                return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
            if (auto r = F.snapshot(0, 0); !r) return std::printf("FAIL snapshot: %s\n", r.error().message.c_str()), 1;
            s[f].resize(lf * nano::kGdpLayers);
            cudaMemcpy(s[f].data(), F.snap_data(0, 0), s[f].size() * 4, cudaMemcpyDeviceToHost);
            if (!W.has_head()) continue;
            lg[f].resize(static_cast<size_t>(K) * V);
            for (int i = 0; i < K; ++i) {
                if (auto r = F.run(std::span<const int32_t>(&ids[static_cast<size_t>(N - K + i)], 1), 1); !r)
                    return std::printf("FAIL step at %d: %s\n", N - K + i, r.error().message.c_str()), 1;
                cudaMemcpy(lg[f].data() + static_cast<size_t>(i) * V, F.logits(), V * 4, cudaMemcpyDeviceToHost);
            }
        }
        F.gdpc_rows = keep;
        double first = 0, worst = 0, sum = 0, big = 0, small = 1e30;
        int wl = 0, wh = 0;
        for (int l = 0; l < nano::kGdpLayers; ++l) {
            double ln = 0, ld = 0;
            for (int h = 0; h < gdp::kHeads; ++h) {
                const float *a = &s[0][static_cast<size_t>(l) * lf + static_cast<size_t>(h) * hf], *c = &s[1][static_cast<size_t>(l) * lf + static_cast<size_t>(h) * hf];
                double num = 0, den = 0, m = 0;
                for (size_t e = 0; e < hf; ++e) {
                    const double d = static_cast<double>(c[e]) - a[e];
                    num += d * d, den += static_cast<double>(a[e]) * a[e], m = std::max(m, std::fabs(static_cast<double>(a[e])));
                }
                const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
                if (l == 0) first = std::max(first, rel);
                if (rel > worst) worst = rel, wl = l, wh = h;
                big = std::max(big, m), small = std::min(small, m), ln += num, ld += den;
            }
            sum += ld > 0 ? std::sqrt(ln / ld) : 0;
        }
        std::printf("S: GDP states after %d rows, chunked against the scan: relative L2 per head at most %.2e in the first GDP layer, "
                    "%.2e in any (layer %d, head %d), mean of the layers %.2e; largest |S| of a head %.3g to %.3g (an f16 operand holds 65504)\n",
                    N - K, first, worst, wl, wh, sum / nano::kGdpLayers, small, big);
        ok = ok && first < 1e-2 && big < 65504;
        if (W.has_head()) {
            double kl = 0, kl_max = 0, half[2] = {};
            int top = 0;
            for (int i = 0; i < K; ++i) {
                const float *a = lg[0].data() + static_cast<size_t>(i) * V, *c = lg[1].data() + static_cast<size_t>(i) * V;
                const RowLp ra = row_lp(a, V), rc = row_lp(c, V);
                const double d = row_kl(a, ra, c, rc, V);
                kl += d, kl_max = std::max(kl_max, d), half[i * 2 / K] += d, top += ra.top == rc.top;
            }
            std::printf("S: the %d decode steps after the read, chunked against the scan: mean KL %.5f (first half %.5f, second %.5f, largest "
                        "%.5f), top-1 the same at %d\n", K, kl / K, half[0] / ((K + 1) / 2), half[1] / std::max(1, K / 2), kl_max, top);
            ok = ok && kl / K < kl_bound;
            if (std::FILE* f = ref_logits.empty() ? nullptr : std::fopen(ref_logits.c_str(), "rb")) {
                std::vector<float> rl(static_cast<size_t>(K) * V);
                const bool got = std::fread(rl.data(), 4, rl.size(), f) == rl.size();
                std::fclose(f);
                for (int r = 0; got && r < 2; ++r) {
                    double k2 = 0;
                    int t2 = 0;
                    for (int i = 0; i < K; ++i) {
                        const float *a = rl.data() + static_cast<size_t>(i) * V, *c = lg[r].data() + static_cast<size_t>(i) * V;
                        const RowLp ra = row_lp(a, V), rc = row_lp(c, V);
                        k2 += row_kl(a, ra, c, rc, V), t2 += ra.top == rc.top;
                    }
                    std::printf("S: decode steps after the %s against the reference %s: mean KL %.5f, top-1 %d of %d\n",
                                r ? "chunked read" : "scanned read", ref_logits.c_str(), k2 / K, t2, K);
                }
            }
        }
    }

    // E: prompt reads in this process, the prompt options off and on (A B B A), or the forms of --speed-forms
    const int on = (fo.prompt_t4x2 ? 1 : 0) | (moe4 ? 2 : 0);
    if (forms.empty() && speed > 0 && on)
        for (int r = 0; r < speed; ++r) forms.insert(forms.end(), {0, on, on, 0});
    if (!forms.empty()) {
        std::map<long long, std::vector<double>> t;
        std::map<long long, std::vector<std::vector<double>>> tchunk;   // --speed-split: per form, per chunk index, its times
        std::map<long long, int> len_of;   // --speed-lens: the read length of each form's reads (the same for all of its reads)
        const int pf_keep = kern::place::prefetch();
        const int pg_keep = F.prompt_graph_rows;
        const int gc_keep = F.gdpc_rows;
        size_t free0 = 0, free1 = 0, total = 0;
        (void)cudaMemGetInfo(&free0, &total);
        for (size_t fi = 0; fi < forms.size(); ++fi) {
            const int f = forms[fi];
            const int len = lens.empty() ? N - K : std::clamp(lens[fi % lens.size()], 2, N - K);
            kern::place::set_prefetch((f & 32) ? 0 : pf_keep);
            kern::prod8g_tma_select((f & 64) ? 0 : -1);
            F.t4x2 = (f & 1) != 0;
            F.moe4 = (f & 2) != 0;
            F.w2a4 = (f & 4) != 0;
            F.w1wide = (f & 8) == 0;
            F.qfuse = (f & 16) == 0;
            F.qread8 = (f & 128) == 0;
            F.gdpc_rows = (f & 524288) ? 0 : gc_keep;
            F.dead_end = (f & 256) == 0;
            F.w1defer = (f & 512) == 0;
            F.qcore8 = (f & 1024) == 0;
            F.dsa_cap = (f & 2048) == 0;
            F.dsa_big = (f & 4096) == 0;
            F.prompt_side = (f & 8192) == 0;
            F.qcore4 = (f & 16384) == 0;
            F.qgdp4 = (f & 32768) == 0;
            F.short8 = (f & 262144) == 0;
            F.dsa8 = (f & 1048576) == 0;
            F.prompt_graph_rows = (f & 65536) ? 0 : (f & 131072) ? chunk : pg_keep;
            // --speed-lens: a form's reads all have one length (the form's key carries it: form + 100,000,000 x length)
            const long long key = lens.empty() ? f : f + 100000000ll * len;
            len_of[key] = len;
            if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
            if (pause_s > 0 && fi % 2 == 1) std::this_thread::sleep_for(std::chrono::duration<double>(pause_s));
            const auto t1 = clk::now();
            if (split) {   // run() syncs before each chunk (its row tables are host-written), so a call's wall time is its chunk's
                auto& tc = tchunk[key];
                for (int c0 = 0, ci = 0; c0 < len; c0 += chunk, ++ci) {
                    const int cn = std::min(chunk, len - c0);
                    const auto tc0 = clk::now();
                    if (auto r = F.run(std::span<const int32_t>(ids.data() + c0, static_cast<size_t>(cn)), c0 + cn == len ? 1 : 0); !r)
                        return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
                    if (auto r = gpu::check(cudaStreamSynchronize(F.stream()), "chunk"); !r)
                        return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
                    if (tc.size() <= static_cast<size_t>(ci)) tc.resize(static_cast<size_t>(ci) + 1);
                    tc[static_cast<size_t>(ci)].push_back(std::chrono::duration<double, std::milli>(clk::now() - tc0).count());
                }
            } else if (auto r = F.run(std::span<const int32_t>(ids.data(), static_cast<size_t>(len)), 1); !r) {
                return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
            }
            t[key].push_back(std::chrono::duration<double, std::milli>(clk::now() - t1).count());
            for (int d = 0; fi % 2 == 0 && d < dec_steps && len + d < N; ++d)
                if (auto r = F.run(std::span<const int32_t>(&ids[static_cast<size_t>(len + d)], 1), 1); !r)
                    return std::printf("FAIL decode: %s\n", r.error().message.c_str()), 1;
        }
        F.t4x2 = F.moe4 = F.w2a4 = F.w1wide = F.qfuse = F.qread8 = F.dead_end = F.w1defer = F.qcore8 = F.dsa_cap = F.dsa_big = F.prompt_side = F.qcore4 =
            F.qgdp4 = F.short8 = F.dsa8 = true;
        F.prompt_graph_rows = pg_keep;
        F.gdpc_rows = gc_keep;
        (void)cudaMemGetInfo(&free1, &total);
        std::printf("E: prompt chunks as graphs so far: %lld updated, %lld built; GPU memory taken by these reads %.1f MiB\n",
                    F.prompt_graph_updates, F.prompt_graph_builds, (static_cast<double>(free0) - static_cast<double>(free1)) / 1048576.0);
        kern::place::set_prefetch(pf_keep);
        kern::prod8g_tma_select(-1);
        std::map<long long, double> mean;
        for (const auto& [key, v] : t) {
            const int f = static_cast<int>(key % 100000000), len = len_of[key];
            double sum = 0;
            for (double x : v) sum += x;
            mean[key] = sum / static_cast<double>(v.size());
            std::string all;
            for (double x : v) all += std::format(" {:.0f}", len / x * 1000.0);
            std::printf("E: form %d (%s, %s experts%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s), %zu reads of %d tokens: mean %.0f ms (%.0f tok/s); tok/s%s\n", f,
                        f & 1 ? "NVFP4 linears on A4 rows" : "NVFP4 linears on f16 rows", f & 2 ? "A4" : "A16",
                        (f & 2) && fo.moe_sparse ? (f & 4) ? (f & 8) ? ", h A4, w1 128 x 32" : ", h A4" : ", h f16" : "",
                        f & 16 ? ", quantization passes" : "", f & 32 ? ", no L2 prefetch" : "", f & 64 ? ", no TMA tiles" : "",
                        f & 128 ? ", int8 passes" : "", f & 256 ? ", no dead ends" : "", f & 512 ? ", w1 requantized at job end" : "",
                        f & 1024 ? ", wo int8 passes" : "", f & 2048 ? ", dsa ctx_cap whole context" : "",
                        f & 4096 ? ", dsa score-budget pieces" : "", f & 8192 ? ", routed after the mixer" : "",
                        f & 16384 ? ", DSA wo A4 pass" : "", f & 32768 ? ", GDP wo A4 pass" : f & 65536 ? ", no graph" : f & 131072 ? ", graph at any size" : "",
                        f & 262144 ? ", router and latent down on bf16 rows" : "",
                        gdpc && !(f & 524288) ? ", GDP cores in chunks" : "", f & 1048576 ? ", exact attention" : "", v.size(), len, mean[key],
                        len / mean[key] * 1000.0, all.c_str());
            if (auto it = tchunk.find(key); it != tchunk.end()) {
                std::string per;
                for (size_t ci = 0; ci < it->second.size(); ++ci) {
                    double cs = 0;
                    for (double x : it->second[ci]) cs += x;
                    per += std::format(" {}: {:.1f}", ci * static_cast<size_t>(chunk), cs / static_cast<double>(it->second[ci].size()));
                }
                std::printf("E: form %d, mean ms of the chunk at position%s\n", f, per.c_str());
            }
        }
        if (lens.empty())
            for (const auto& [f, m] : mean)
                if (f != mean.begin()->first)
                    std::printf("E: form %d against form %d %+.1f %% tok/s\n", static_cast<int>(f), static_cast<int>(mean.begin()->first),
                                (mean.begin()->second / m - 1.0) * 100.0);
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
