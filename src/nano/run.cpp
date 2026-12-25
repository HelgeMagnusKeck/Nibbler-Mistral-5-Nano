// run.cpp - nano_run.exe: loads Mistral 5 Nano, reads a prompt of token ids, writes n tokens (greedy, or temperature /
// top-k / top-p / min-p on the host, sample.h) and prints the ids, the load and prompt times and the decode speed. Run it through
// tools\gpu.ps1 -TimeoutSec 180.
//   nano_run [--models <dir>] --ids <file or comma list> [--n 64] [--temp 0] [--top-k 0] [--top-p 1] [--min-p 0] [--seed 1]
//            [--chunk 512] [--no-stop] [--trunk8] [--head8] [--mtp N] [--mtp-hot K] [--cand] [--runs N,N,..] [--blocks N]
//   --trunk8 / --head8: K8 block linears / head; --mtp N: MTP speculative rounds of N draft tokens (0..8); --mtp-hot K:
//   drafts over K hot ids (forward.h); --cand: sampled rows from the GPU's candidates, as the engine samples (the same
//   tokens for top-p 1; without it every sampled row is read whole on the host, and round times are not the engine's);
//   --runs N,N,..: one load, the run without drafts, then one run per entry with that many drafts (2,1,1,2: A B B A),
//   each compared token for token with the first (--mtp is then the largest entry); --blocks N: a truncated model
//   (blocks 0..N-1, then the head; meaningless tokens). Options, default off. The context is the prompt plus --n (at
//   least 2,048).
//   --head-screen C (with --head8; head_screen.h): decode rows through the 4-bit head screen, at most C ids rescored per
//   row (the margin from the sampling flags, Forward::screen_margin); prints the screen's counts per run.
//   --screen-runs 0,1,1,0: one load, one run per entry with the screen off (0: the full head, from host memory then)
//   or on (1), +2: with --mtp's drafts (else none), each compared token for token with the first. --dump-h FILE: the
//   final hidden rows of every pass.
//   --kv8: the FP8 K/V cache; --vq DIR [--vq-r13]: Flash's hVQ experts, --prompt-moe8 its prompt option.
//   --prompt-a8 N (with --trunk8), --prompt-moe4, --prompt-t4x2 (with --trunk4): the prompt options of forward.h.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/forward.h"
#include "src/nano/generate.h"
#include "src/nano/sample.h"
#include "src/nano/weights.h"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::vector<int32_t> parse_ids(const std::string& arg) {
    std::string text = arg;
    if (arg.find_first_not_of("0123456789, \t\r\n") != std::string::npos) {   // a file
        std::FILE* f = std::fopen(arg.c_str(), "rb");
        if (!f) return {};
        text.clear();
        char buf[4096];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
        std::fclose(f);
    }
    std::vector<int32_t> ids;
    long v = -1;
    for (char ch : text) {
        if (ch >= '0' && ch <= '9') v = (v < 0 ? 0 : v * 10) + (ch - '0');
        else if (v >= 0) ids.push_back(static_cast<int32_t>(v)), v = -1;
    }
    if (v >= 0) ids.push_back(static_cast<int32_t>(v));
    return ids;
}

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview", ids_arg;
#else   // the same folders as WSL sees them
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview", ids_arg;
#endif
    int n_gen = 64, chunk = 512, mtp = 0, mtp_hot = 0, blocks = fp4::profile::kBlocks;
    fp4::nano::SampleParams sp;
    sp.temperature = 0.f, sp.top_p = 1.f, sp.min_p = 0.f, sp.top_k = 0, sp.seed = 1;
    bool stop = true, cand = false, kv8 = false;
    std::string dump_h;   // --dump-h: the final hidden rows h of every pass, appended (bf16 [rows][3072])
    std::vector<int> runs;   // --runs: drafts per run
    int head_screen = 0;
    std::vector<int> sruns;  // --screen-runs: screen off (0) / on (1) per run
    int prompt_a8 = 0;
    bool prompt_moe4 = false, prompt_moe8 = false, prompt_t4x2 = false;
    fp4::nano::PlanOptions po;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--models") models = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--temp") sp.temperature = static_cast<float>(std::atof(next().c_str()));
        else if (a == "--top-k") sp.top_k = std::atoi(next().c_str());
        else if (a == "--top-p") sp.top_p = static_cast<float>(std::atof(next().c_str()));
        else if (a == "--min-p") sp.min_p = static_cast<float>(std::atof(next().c_str()));
        else if (a == "--seed") sp.seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--chunk") chunk = std::atoi(next().c_str());
        else if (a == "--no-stop") stop = false;
        else if (a == "--trunk8") po.trunk8 = true;
        else if (a == "--head8") po.head8 = true;
        else if (a == "--trunk4") po.trunk4 = static_cast<unsigned>(std::max(0, fp4::nano::parse_trunk4(next())));   // weights.h
        else if (a == "--trunk4-skip") po.trunk4_skip = static_cast<uint64_t>(std::max(0LL, fp4::nano::parse_blocks(next())));
        else if (a == "--trunk4-file") po.trunk4_file = next();
        else if (a == "--vq") po.vq_dir = next();   // Flash: the hVQ release's folder
        else if (a == "--vq-r13") po.vq_residual = false;
        else if (a == "--kv8") kv8 = true;
        else if (a == "--mtp") mtp = std::atoi(next().c_str());
        else if (a == "--mtp-hot") mtp_hot = std::atoi(next().c_str());
        else if (a == "--cand") cand = true;
        else if (a == "--runs") {
            for (const int m : parse_ids(next())) runs.push_back(m), mtp = std::max(mtp, m);
            if (runs.empty()) return std::fprintf(stderr, "--runs: draft counts, comma-separated\n"), 2;
        }
        else if (a == "--blocks") blocks = std::atoi(next().c_str());
        else if (a == "--dump-h") dump_h = next();
        else if (a == "--head-screen") head_screen = std::atoi(next().c_str()), po.head_screen = head_screen > 0;
        else if (a == "--head-basis") po.head_basis = next();   // head_screen in reduced dimensions (head_screen.h)
        else if (a == "--screen-runs") sruns = parse_ids(next());
        else if (a == "--prompt-a8") prompt_a8 = std::atoi(next().c_str());
        else if (a == "--prompt-moe4") prompt_moe4 = true;
        else if (a == "--prompt-moe8") prompt_moe8 = true;
        else if (a == "--prompt-t4x2") prompt_t4x2 = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    const std::vector<int32_t> prompt = parse_ids(ids_arg);
    if (prompt.empty()) {
        std::fprintf(stderr, "usage: nano_run [--models dir] --ids <file or 1,2,3> [--n 64] [--temp 0] [--top-p 1] [--min-p 0]\n");
        return 2;
    }
    auto dev = fp4::gpu::start();
    if (!dev) return std::fprintf(stderr, "%s\n", dev.error().message.c_str()), 1;
    const auto t0 = Clock::now();
    po.mtp = mtp > 0;
    if (blocks < fp4::profile::kBlocks) po.end_block = blocks, po.head = 1;
    auto plan = fp4::nano::make_plan(models, po);
    if (!plan) return std::fprintf(stderr, "%s\n", plan.error().message.c_str()), 1;
    fp4::nano::ForwardOptions fo;
    fo.max_chunk = chunk;
    fo.mtp = mtp;
    fo.kv8 = kv8;
    fo.mtp_hot = mtp_hot;
    fo.head_screen = head_screen;
    fo.prompt_a8 = po.trunk8 ? prompt_a8 : 0;
    fo.prompt_moe4 = prompt_moe4;
    fo.prompt_moe8 = prompt_moe8;
    fo.prompt_t4x2 = po.trunk4 != 0 && prompt_t4x2;
    fo.max_context = std::max(fp4::nano::kTopK, static_cast<int>(prompt.size()) + n_gen + 4);
    auto arena = fp4::gpu::Arena::create(plan->device_bytes() + fp4::nano::Forward::device_bytes(fo));
    if (!arena) return std::fprintf(stderr, "%s\n", arena.error().message.c_str()), 1;
    auto stream = fp4::gpu::Stream::create();
    if (!stream) return std::fprintf(stderr, "%s\n", stream.error().message.c_str()), 1;
    auto w = fp4::nano::load(std::move(*plan), **arena, stream->get());
    if (!w) return std::fprintf(stderr, "load: %s\n", w.error().message.c_str()), 1;
    const double load_ms = ms_since(t0);
    auto f = fp4::nano::Forward::create(**w, **arena, fo, stream->get());
    if (!f) return std::fprintf(stderr, "%s\n", f.error().message.c_str()), 1;
    const auto& st = (*w)->stats;
    std::printf("load: %.1f s (reads %.1f s, %.2f GB, experts to NVFP4 %.2f s, %llu of %llu blocks re-rounded, %llu codes changed)\n",
                load_ms / 1000, st.io_s, st.read_bytes / 1e9, st.experts_s, static_cast<unsigned long long>(st.inexact_blocks),
                static_cast<unsigned long long>(st.expert_blocks), static_cast<unsigned long long>(st.changed_codes));
    std::printf("GPU arena: %.2f GiB used of %.2f GiB; mapped host %.2f GiB\n", (*arena)->device_used() / 1073741824.0,
                (*arena)->device_capacity() / 1073741824.0, (*arena)->mapped_total() / 1073741824.0);
    if (auto pl = (*arena)->verify(); pl) std::printf("%s", pl->report.c_str());

    std::FILE* dump = nullptr;
    std::vector<uint16_t> hbuf;
    if (!dump_h.empty()) {
        dump = std::fopen(dump_h.c_str(), "wb");
        if (!dump) return std::fprintf(stderr, "cannot write %s\n", dump_h.c_str()), 1;
        (*f)->probe.hidden = [&](int, int n, const uint16_t* h) {
            hbuf.resize(static_cast<size_t>(n) * fp4::nano::kDim);
            if (cudaMemcpy(hbuf.data(), h, hbuf.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess) std::fwrite(hbuf.data(), 2, hbuf.size(), dump);
        };
    }
    fp4::nano::GenOptions go;
    go.n = n_gen, go.sp = sp, go.stop = stop, go.cand = cand;
    auto median = [](std::vector<double> v) { return v.empty() ? 0.0 : (std::sort(v.begin(), v.end()), v[v.size() / 2]); };
    // One generation with m drafts per round: its statistics on one line (empty on failure).
    const float margin = fp4::nano::Forward::screen_margin(sp.temperature <= 0.f, sp.temperature, sp.min_p, sp.top_p, sp.penalized());
    if (head_screen > 0) (*f)->screen(0, margin);
    auto one = [&](int m) -> std::vector<int32_t> {
        go.mtp = m;
        fp4::nano::GenStats gs;
        (*f)->reset_screen_stats();
        auto gen = fp4::nano::generate(**f, 0, prompt, go, &gs);
        if (!gen) {
            std::fprintf(stderr, "generate (mtp %d): %s\n", m, gen.error().message.c_str());
            return {};
        }
        const size_t steps = gen->empty() ? 0 : gen->size() - 1;
        std::printf("mtp %d: prompt %zu tokens in %.1f ms (%.1f tok/s); decode %zu tokens in %.1f ms (%.2f tok/s), %d rounds, round median %.2f ms",
                    m, prompt.size(), gs.prompt_ms, prompt.size() * 1000.0 / gs.prompt_ms, steps, gs.decode_ms,
                    steps ? steps * 1000.0 / gs.decode_ms : 0.0, gs.rounds, median(gs.round_ms));
        if (m > 0 && gs.rounds > 0)
            std::printf(" (draft %.2f + verify %.2f); %d of %d drafts accepted (%.1f %%), %.3f tokens per round", median(gs.draft_ms),
                        median(gs.verify_ms), gs.accepted, gs.drafted, gs.drafted ? 100.0 * gs.accepted / gs.drafted : 0.0,
                        static_cast<double>(steps) / gs.rounds);
        std::printf("\n");
        if (head_screen > 0) {
            const auto& ss = (*f)->screen_stats();
            std::printf("  head screen (margin %.4f): %lld steps, %lld rows; full head in %lld steps (%lld rows; %lld rows over %d "
                        "ids); %.1f ids rescored per row, the most %d\n",
                        margin, ss.steps, ss.rows, ss.fallback_steps, ss.fallback_rows, ss.over_rows, std::min(fp4::nano::kVocab, 4 * head_screen),
                        ss.rows > ss.fallback_rows ? static_cast<double>(ss.rescored) / static_cast<double>(ss.rows - ss.fallback_rows) : 0.0,
                        ss.most);
        }
        std::fflush(stdout);
        return std::move(*gen);
    };
    std::vector<int32_t> out;
    bool same = true;
    if (!sruns.empty()) {
        if (head_screen <= 0) return std::fprintf(stderr, "--screen-runs needs --head-screen\n"), 2;
        for (size_t k = 0; k < sruns.size(); ++k) {
            (*f)->screen(0, sruns[k] & 1 ? margin : -1.f);
            std::printf("screen %s: ", sruns[k] & 1 ? "on" : "off");
            const std::vector<int32_t> g = one(sruns[k] & 2 ? mtp : 0);
            if (g.empty()) return 1;
            if (k == 0) {
                out = g;
                continue;
            }
            size_t i = 0;
            while (i < g.size() && i < out.size() && g[i] == out[i]) ++i;
            if (g != out)
                std::printf("FAIL screen %s: the tokens differ from the first run's at token %zu of %zu\n", sruns[k] & 1 ? "on" : "off", i, out.size());
            same = same && g == out;
        }
        std::printf("%s: every run gives the %zu tokens of the first\n", same ? "PASS" : "FAIL", out.size());
    } else if (runs.empty()) {
        out = one(mtp);
        if (out.empty()) return 1;
    } else {
        out = one(0);
        if (out.empty()) return 1;
        for (const int m : runs) {
            const std::vector<int32_t> g = one(m);
            size_t i = 0;
            while (i < g.size() && i < out.size() && g[i] == out[i]) ++i;
            if (g != out) std::printf("FAIL mtp %d: the tokens differ from those without drafts at token %zu of %zu\n", m, i, out.size());
            same = same && g == out;
        }
        std::printf("%s: every run gives the %zu tokens without drafts\n", same ? "PASS" : "FAIL", out.size());
    }
    std::printf("ids:");
    for (size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? "," : " ", out[i]);
    std::printf("\n");
    if (dump) std::fclose(dump);
    return same ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
