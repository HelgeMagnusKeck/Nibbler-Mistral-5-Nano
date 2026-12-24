// beside.cpp - nano_beside --lab: lever 72's question on the whole model, before anything is built. Does a writers'
// decode step run usefully beside a long prompt chunk when the two sit on streams of different priority? Two Forward
// passes on one set of weights, each with its own work memory and caches: W (writers, 8 slots, one-row decode steps
// through their graph) and R (one reader, prompt chunks of --chunk rows in the App's prompt forms). Measured: a chunk
// alone, the writers' steps alone, then the chunk on a low-priority stream (R's, on a thread of its own) while the
// writers step in a loop on a high-priority stream, and once more with both at the same priority. Stream priorities
// only order the block scheduler (no preemption): a writers' kernel waits for chunk CTAs to finish on an SM.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 300 build\<b>\bin\nano_beside.exe --lab 1 [--models dir] [--trunk4-file f]
//      [--chunk 8192] [--writers 1,3,7] [--reps 2] [--steps 24] [--gaps 0] [--equal 1] [--green K] [--fork 0]
// --gaps G[,G..]: beside the read the writers start a step at most every G ms (0: back to back), so the writers' share of
// the GPU while a prompt is read can be set; --equal 0 leaves out the runs at equal priority. --green K: also the two
// apart in space, each on SMs of its own (green contexts, cudaGreenCtxCreate): the writers on K SMs, the reader on the
// rest; each alone there, then both at once (the reader's routed branch beside its mixer, lever 57b, is off there: its
// second stream would run on every SM). Give --fork 0 with it: a Forward's second and third streams belong to no green
// context, so the writers' decode branches would run on every SM too (--fork 0 takes them from every Forward, the
// all-SM rows included). --green needs CUDA 13.1 or later (the runtime's green-context calls).
// The trunk4 groups are the App's but the MTP block (both passes run without MTP: the reader's MTP head pass over
// the chunk, about 4 % of a read, is left out, and no NVFP4 product of the reader shares the weights' f16 scratch with
// the writers' NVFP4 products).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/dims.h"
#include "src/nano/forward.h"
#include "src/nano/weights.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

const char* kPrompts[] = {
    "Write a C++ class for a thread-safe bounded queue with push, pop and try_pop, and explain the locking.",
    "Write a Python function that parses an INI file into nested dictionaries, with error handling.",
    "Write a JavaScript module that implements an LRU cache with get, set and a size limit.",
    "Write a Rust program that reads a CSV file and prints the average of each numeric column.",
    "Write a C# class that retries an async operation with exponential backoff and cancellation.",
    "Write a Go HTTP handler that accepts JSON, validates two fields and stores them in a map.",
    "Write a SQL schema for a small library system with books, members and loans, and three queries.",
    "Write a TypeScript function that deep-merges two objects, with types and tests.",
};

std::string read_file(const char* path) {
    std::string s;
    if (std::FILE* f = std::fopen(path, "rb")) {
        char buf[65536];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
        std::fclose(f);
    }
    return s;
}

std::vector<int> parse_list(const std::string& v) {
    std::vector<int> out;
    for (size_t p = 0; p < v.size();) {
        const size_t q = v.find(',', p);
        out.push_back(std::atoi(v.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str()));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return out;
}

// Greedy writers on the slots 0 .. n-1 of a Forward: one step (graph) and the argmax, as the engine's round does.
struct Writers {
    nano::Forward* F = nullptr;
    std::vector<int32_t> next = std::vector<int32_t>(8);
    std::vector<int32_t> am = std::vector<int32_t>(8);
    bool step(int n) {
        std::vector<int> sl(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) sl[static_cast<size_t>(i)] = i;
        if (auto r = F->step(sl, std::span<const int32_t>(next.data(), static_cast<size_t>(n))); !r)
            return std::printf("step: %s\n", r.error().message.c_str()), false;
        if (!F->argmax(std::span<int32_t>(am.data(), static_cast<size_t>(n)))) return false;
        for (int i = 0; i < n; ++i) next[static_cast<size_t>(i)] = am[static_cast<size_t>(i)];
        return true;
    }
};

int lab(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
    const char* local = std::getenv("LOCALAPPDATA");   // the App's download of the 4-bit side file
    std::string t4file = std::string(local ? local : "") + "\\Nibbler-Mistral\\models\\trunk4\\trunk-nvfp4.safetensors";
#else
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
    const char* user = std::getenv("USER");
    std::string t4file = "/mnt/c/Users/" + std::string(user ? user : "") + "/AppData/Local/Nibbler-Mistral/models/trunk4/trunk-nvfp4.safetensors";
#endif
    std::string t4groups = "gdp,dsa,dense,shared", writers_s = "1,3,7";
    int chunk = 8192, reps = 2, steps = 24;
    bool equal = true;
    int green = 0;
    std::string gaps_s = "0";
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--lab") {}
        else if (a == "--models") models = v;
        else if (a == "--trunk4-file") t4file = v;
        else if (a == "--trunk4") t4groups = v;
        else if (a == "--chunk") chunk = std::atoi(v.c_str());
        else if (a == "--writers") writers_s = v;
        else if (a == "--reps") reps = std::max(1, std::atoi(v.c_str()));
        else if (a == "--steps") steps = std::max(4, std::atoi(v.c_str()));
        else if (a == "--gaps") gaps_s = v;
        else if (a == "--equal") equal = std::atoi(v.c_str()) != 0;
        else if (a == "--green") green = std::max(0, std::atoi(v.c_str()));
        else if (a == "--fork") {   // 0: every Forward's passes in one chain, no second or third stream (NIBBLER_NANO_FORK=0)
#ifdef _WIN32
            if (std::atoi(v.c_str()) == 0) _putenv("NIBBLER_NANO_FORK=0");
#else
            if (std::atoi(v.c_str()) == 0) setenv("NIBBLER_NANO_FORK", "0", 1);
#endif
        }
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    const std::vector<int> nws = parse_list(writers_s), gaps = parse_list(gaps_s);
    for (int n : nws)
        if (n < 1 || n > 8) return std::printf("FAIL --writers 1..8\n"), 1;
    if (chunk < 64 || chunk > 16384) return std::printf("FAIL --chunk 64..16384\n"), 1;

    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(models, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    std::vector<std::vector<int32_t>> prompts(8);
    for (int q = 0; q < 8; ++q)
        tok.encode_with_special(std::string("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]") + kPrompts[q] + "[/INST]",
                                prompts[static_cast<size_t>(q)]);
    // the reader's prompt: this repo's source, as the joinbench's joiner reads
    std::string src;
    for (const char* f : {"src/nano/engine.cpp", "src/nano/forward.cpp", "src/nano/weights.cpp", "src/nano/README.md"}) src += read_file(f);
    if (src.empty()) return std::printf("FAIL no source text (run from the work tree's root)\n"), 1;
    std::vector<int32_t> rids;
    tok.encode_with_special("<s>[INST]```cpp\n", rids);
    for (std::vector<int32_t> part; static_cast<int>(rids.size()) < chunk;) {
        part.clear();
        tok.encode(src, part);
        rids.insert(rids.end(), part.begin(), part.end());
    }
    rids.resize(static_cast<size_t>(chunk));

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    nano::PlanOptions po;
    po.trunk8 = true, po.head8 = true, po.head_screen = true, po.mtp = false;
    const int t4 = t4groups == "none" ? 0 : nano::parse_trunk4(t4groups);
    if (t4 < 0) return std::printf("FAIL --trunk4 %s\n", t4groups.c_str()), 1;
    po.trunk4 = static_cast<unsigned>(t4);
    if (t4) po.trunk4_file = t4file;
    po.h16_rows = 4096;
    po.moe_sparse = true, po.expert_s2 = true;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fw;   // the writers: decode steps of up to 8 rows
    fw.max_chunk = 512, fw.slots = 8, fw.max_logit_rows = 8, fw.max_context = 8192;
    fw.head_screen = 16384, fw.kv8 = true, fw.moe_sparse = true;
    fw.prompt_a8 = 2, fw.prompt_moe4 = true, fw.prompt_t4x2 = t4 != 0;
    nano::ForwardOptions fr = fw;   // the reader: one slot, chunks of `chunk` rows
    fr.max_chunk = chunk, fr.slots = 1, fr.max_logit_rows = 1, fr.max_context = chunk + 64, fr.head_screen = 0;
    const size_t extra = green > 0 ? nano::Forward::device_bytes(fw) + nano::Forward::device_bytes(fr) : 0;
    auto arena = gpu::Arena::create(plan->device_bytes() + 2 * nano::Forward::device_bytes(fw) + nano::Forward::device_bytes(fr) + extra);
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    // priorities: lower number = higher priority; 0 is the least (and the default)
    auto s_hi = gpu::Stream::create(dev->priority_greatest);
    auto s_lo = gpu::Stream::create(dev->priority_least);
    auto s_lo2 = gpu::Stream::create(dev->priority_least);
    if (!s_hi || !s_lo || !s_lo2) return std::printf("FAIL streams\n"), 1;
    const auto tl = Clock::now();
    auto wr = nano::load(std::move(*plan), **arena, s_hi->get());
    if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
    auto Fw_hi = nano::Forward::create(**wr, **arena, fw, s_hi->get());     // writers, high priority
    auto Fw_lo = nano::Forward::create(**wr, **arena, fw, s_lo2->get());    // writers, the reader's priority
    auto Fr = nano::Forward::create(**wr, **arena, fr, s_lo->get());        // the reader, low priority
    if (!Fw_hi || !Fw_lo || !Fr) return std::printf("FAIL forward create\n"), 1;
    // --green K: the SMs split into a group of K for the writers and the rest for the reader, a green context and a
    // stream on each
    std::unique_ptr<nano::Forward> Fw_g, Fr_g;
#if CUDART_VERSION >= 13010   // the runtime's green-context calls (not in CUDA 13.0, the Linux build's)
    if (green > 0) {
        cudaDevResource sm{}, grp[24]{}, rest{};
        unsigned int ng = 24;
        cudaDevResourceDesc_t dw = nullptr, dr = nullptr;
        cudaExecutionContext_t cw = nullptr, cr = nullptr;
        cudaStream_t sw = nullptr, sr = nullptr;
        cudaError_t e = cudaDeviceGetDevResource(0, &sm, cudaDevResourceTypeSm);
        // groups that can hold the largest thread clusters: split without this flag, a 16-SM group failed the first
        // 8-CTA cluster launch (error 912, cluster misconfiguration)
        if (e == cudaSuccess)
            e = cudaDevSmResourceSplitByCount(grp, &ng, &sm, &rest, cudaDevSmResourceSplitMaxPotentialClusterSize,
                                              static_cast<unsigned>(green));
        unsigned int rsm = 0;
        if (e == cudaSuccess && ng < 1) e = cudaErrorInvalidValue;
        if (e == cudaSuccess) {
            // the reader: every other group, and the remainder when there is one
            cudaDevResource rd[25]{};
            unsigned int nr = 0;
            for (unsigned int g = 1; g < ng; ++g) rd[nr++] = grp[g], rsm += grp[g].sm.smCount;
            if (rest.sm.smCount > 0) rd[nr++] = rest, rsm += rest.sm.smCount;
            e = cudaDevResourceGenerateDesc(&dw, &grp[0], 1);
            if (e == cudaSuccess) e = nr > 0 ? cudaDevResourceGenerateDesc(&dr, rd, nr) : cudaErrorInvalidValue;
        }
        if (e == cudaSuccess) e = cudaGreenCtxCreate(&cw, dw, 0, 0);
        if (e == cudaSuccess) e = cudaGreenCtxCreate(&cr, dr, 0, 0);
        if (e == cudaSuccess) e = cudaExecutionCtxStreamCreate(&sw, cw, cudaStreamNonBlocking, dev->priority_greatest);
        if (e == cudaSuccess) e = cudaExecutionCtxStreamCreate(&sr, cr, cudaStreamNonBlocking, dev->priority_least);
        if (e != cudaSuccess) return std::printf("FAIL green contexts: %s\n", cudaGetErrorString(e)), 1;
        std::printf("green contexts: %u SMs (partition at least %u, alignment %u): writers %u SMs, reader %u SMs\n", sm.sm.smCount,
                    sm.sm.minSmPartitionSize, sm.sm.smCoscheduledAlignment, grp[0].sm.smCount, rsm);
        auto a = nano::Forward::create(**wr, **arena, fw, sw);
        auto b = nano::Forward::create(**wr, **arena, fr, sr);
        if (!a || !b) return std::printf("FAIL forward create (green)\n"), 1;
        Fw_g = std::move(*a), Fr_g = std::move(*b);
        Fr_g->prompt_side = false;
    }
#else
    if (green > 0) return std::printf("FAIL --green needs CUDA 13.1 or later\n"), 1;
#endif
    std::printf("loaded in %.1f s; GPU arena %.2f GiB; trunk4 %s, kv8, moe_sparse, prompt_a8 2, prompt_moe4, prompt_t4x2; "
                "stream priorities %d (high) .. %d (low); reader chunk %d rows\n",
                ms_since(tl) / 1000, (*arena)->device_used() / 1073741824.0, nano::trunk4_text(po.trunk4).c_str(), dev->priority_greatest,
                dev->priority_least, chunk);
    std::fflush(stdout);

    // writers: their prompts read and a few steps of every row count (graphs captured before anything is timed)
    Writers W[3];
    W[0].F = Fw_hi->get(), W[1].F = Fw_lo->get(), W[2].F = Fw_g.get();
    for (Writers& w : W) {
        if (!w.F) continue;
        for (int i = 0; i < 8; ++i) {
            w.F->screen(i, 0.f);
            if (auto r = w.F->run(i, prompts[static_cast<size_t>(i)], 1); !r)
                return std::printf("FAIL writer prompt (%s): %s\n", w.F == Fw_g.get() ? "green" : "all SMs", r.error().message.c_str()), 1;
            int32_t t = 0;
            if (!w.F->argmax(std::span<int32_t>(&t, 1))) return std::printf("FAIL argmax\n"), 1;
            w.next[static_cast<size_t>(i)] = t;
        }
        for (int n : nws)
            for (int k = 0; k < 3; ++k)
                if (!w.step(n)) return std::printf("FAIL warm step\n"), 1;
    }
    auto read = [&](nano::Forward& R) -> double {
        if (!R.reset(0)) return -1;
        const auto t0 = Clock::now();
        if (!R.run_snap(0, rids, 1, std::span<const nano::Forward::SnapAt>())) return -1;
        return ms_since(t0);
    };
    // the reader alone (the first read warms its kernels), on every SM and on its green group
    auto reader_alone = [&](nano::Forward& R, const char* where) -> double {
        std::vector<double> t;
        for (int k = 0; k < reps + 1; ++k) {
            const double ms = read(R);
            if (ms < 0) return -1;
            if (k > 0) t.push_back(ms);
        }
        const double m = median(t);
        std::printf("reader alone (%s): chunk of %d rows %.1f ms (%.0f rows/s; reads:", where, chunk, m, chunk / m * 1e3);
        for (double v : t) std::printf(" %.1f", v);
        std::printf(")\n");
        return m;
    };
    std::printf("\n");
    const double chunk_alone = reader_alone(**Fr, "all SMs");
    const double chunk_alone_g = Fr_g ? reader_alone(*Fr_g, "green group") : 0;
    if (chunk_alone < 0 || chunk_alone_g < 0) return std::printf("FAIL read\n"), 1;
    // the writers alone
    std::vector<double> alone_s(9, 0);
    for (int n : nws)
        for (int g = 0; g < (Fw_g ? 2 : 1); ++g) {
            std::vector<double> t;
            for (int k = 0; k < steps; ++k) {
                const auto t0 = Clock::now();
                if (!W[g == 0 ? 0 : 2].step(n)) return std::printf("FAIL step\n"), 1;
                t.push_back(ms_since(t0));
            }
            if (g == 0) alone_s[static_cast<size_t>(n)] = median(t);
            std::printf("writers alone (%s): %d rows, step + argmax %.2f ms (median of %d)\n", g == 0 ? "all SMs" : "green group", n, median(t),
                        steps);
        }
    std::fflush(stdout);

    // beside: the read on its thread (low priority), the writers stepping on this one until it ends (a step started at
    // most every `gap` ms); pause: the longest time without a finished step while the read ran
    std::printf("\n%-8s %-5s %5s %10s %8s %6s %9s %9s %9s %10s %10s\n", "writers", "prio", "gap", "chunk ms", "x alone", "steps", "step med",
                "pause max", "first ms", "writer t/s", "gain/loss");
    for (int n : nws)
        for (int pr = 0; pr < 3; ++pr)
            for (int gap : gaps) {
                if (pr == 1 && (!equal || gap > 0)) continue;
                if (pr == 2 && !Fw_g) continue;
                nano::Forward& R = pr == 2 ? *Fr_g : **Fr;
                for (int rep = 0; rep < reps; ++rep) {
                    Writers& w = W[pr];
                    std::atomic<int> phase{0};
                    double cms = 0;
                    std::thread th([&] {
                        if (!R.reset(0)) {
                            cms = -1, phase = 2;
                            return;
                        }
                        phase = 1;
                        const auto t0 = Clock::now();
                        cms = R.run_snap(0, rids, 1, std::span<const nano::Forward::SnapAt>()) ? ms_since(t0) : -1;
                        phase = 2;
                    });
                    while (phase.load() == 0) std::this_thread::yield();
                    const auto t0 = Clock::now();
                    std::vector<double> st;
                    double first = -1, last_end = 0, pause = 0;
                    while (phase.load() != 2) {
                        const auto s0 = Clock::now();
                        if (!w.step(n)) {
                            th.join();
                            return std::printf("FAIL step beside the read\n"), 1;
                        }
                        st.push_back(ms_since(s0));
                        const double end = ms_since(t0);
                        pause = std::max(pause, end - last_end), last_end = end;
                        if (first < 0) first = end;
                        while (gap > 0 && phase.load() != 2 && ms_since(s0) < gap) std::this_thread::yield();
                    }
                    th.join();
                    if (cms < 0) return std::printf("FAIL read beside the writers\n"), 1;
                    pause = std::max(pause, cms - last_end);
                    // the writers' tokens during the read, and what the overlap gives against today's order (the read, then
                    // a step): writers' step time won (steps x their time alone) less the read's extra time
                    const double tps = static_cast<double>(st.size()) * n / (cms / 1e3);
                    const double won = static_cast<double>(st.size()) * alone_s[static_cast<size_t>(n)] - (cms - chunk_alone);
                    std::printf("%-8d %-5s %5d %10.1f %8.3f %6zu %9.2f %9.1f %9.1f %10.1f %+10.1f\n", n,
                                pr == 0 ? "high" : pr == 1 ? "equal" : "green", gap, cms,
                                cms / chunk_alone, st.size(), median(st), pause, first, tps, won);
                    std::fflush(stdout);
                }
            }
    std::printf("\n(gain/loss ms: the writers' steps done beside the read at their time alone, less the read's extra time; > 0: the GPU "
                "did more work in the same time than in today's order)\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; i += 2)
        if (std::string(argv[i]) == "--lab" && std::atoi(argv[i + 1]) != 0) return lab(argc, argv);
    std::printf("usage: nano_beside --lab 1 [options] (see the head of tests/nano/beside.cpp)\n");
    return 1;
}
