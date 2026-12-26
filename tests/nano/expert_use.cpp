// expert_use.cpp - nano_expert_use: lever 58's usage record, the engine's own count of which routed experts the prompts
// choose. The whole model in the App's formats (trunk8, head8, trunk4 gdp,dsa,dense,shared from the calibrated side
// file, kv8, moe_sparse with expert_s2, the prompt options) reads each prompt of a file and writes --tokens tokens
// greedily (plain decode steps, --slots prompts at once), the router probe counting every (MoE layer, expert) choice of
// prompt rows and of written rows apart, per group of prompts. tools/nano/expert_rank.py turns the record into
// coverage curves, the stability across groups and the ranking file the option experts_host loads by.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 600 build\<name>\bin\nano_expert_use.exe --prompts FILE --out FILE
//      [--models dir] [--trunk4-file f] [--tokens 256] [--slots 8] [--chunk 2048]
//      [--trace FILE] [--inputs FILE --input-rows 1500]
// The prompts file: one user message per line (\n, \t and \\ stand for a line break, a tab and a backslash); a line
// "## name" starts a group, "## name think" one whose prompts are sent with thinking on (reasoning_effort high); other
// lines starting with # are left out.
// The record (little-endian): "NEU1", int32 groups, MoE layers, experts; per group a 32-byte name, int32 prompts,
// prompt rows, written rows; then uint32 counts [group][0 prompt rows, 1 written rows][layer][expert].
// --trace (lever 60, tools/nano/expert_cache_sim.py): every row's choices in order: "NET1", int32 MoE layers, experts per
// row, rows; per row int32 prompt (its number in the file), group, kind (0 prompt, 1 written), then uint16 [layers][10].
// --inputs: the BF16 rows the routers read (the shortcut read) of the first --input-rows written rows: "NEI1", int32 MoE
// layers, width, rows; per row int32 trace row; then per pass bf16 [layers][rows of the pass][width] (passes in order).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/dims.h"
#include "src/nano/forward.h"
#include "src/nano/weights.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;
using Clock = std::chrono::steady_clock;
double s_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Group {
    std::string name;
    bool think = false;
    int prompts = 0;
    long long prompt_rows = 0, written_rows = 0;
};
struct Job {
    int group = 0, number = 0;
    std::vector<int32_t> ids;
};

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
    std::string t4file = "D:\\Models\\nano-w4cal\\trunk-nvfp4.safetensors";
#else
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
    std::string t4file = "/mnt/d/Models/nano-w4cal/trunk-nvfp4.safetensors";
#endif
    std::string prompts_file, out_file, trace_file, inputs_file;
    int tokens = 256, slots = 8, chunk = 2048, input_rows = 1500;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--models") models = v;
        else if (a == "--trunk4-file") t4file = v;
        else if (a == "--prompts") prompts_file = v;
        else if (a == "--out") out_file = v;
        else if (a == "--trace") trace_file = v;
        else if (a == "--inputs") inputs_file = v;
        else if (a == "--input-rows") input_rows = std::max(1, std::atoi(v.c_str()));
        else if (a == "--tokens") tokens = std::max(0, std::atoi(v.c_str()));
        else if (a == "--slots") slots = std::clamp(std::atoi(v.c_str()), 1, 16);
        else if (a == "--chunk") chunk = std::clamp(std::atoi(v.c_str()), 64, 8192);
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    if (prompts_file.empty() || out_file.empty()) return std::printf("FAIL --prompts FILE and --out FILE are needed\n"), 1;

    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(models, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    std::vector<Group> groups;
    std::deque<Job> jobs;
    int max_ids = 0;
    {
        std::FILE* pf = std::fopen(prompts_file.c_str(), "rb");
        if (!pf) return std::printf("FAIL cannot open %s\n", prompts_file.c_str()), 1;
        std::string all;
        char buf[4096];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, pf)) > 0;) all.append(buf, n);
        std::fclose(pf);
        for (size_t p = 0; p < all.size();) {
            size_t q = all.find('\n', p);
            if (q == std::string::npos) q = all.size();
            std::string line = all.substr(p, q - p);
            p = q + 1;
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (line.rfind("## ", 0) == 0) {
                Group g;
                g.name = line.substr(3);
                if (g.name.size() > 6 && g.name.ends_with(" think")) g.think = true, g.name.resize(g.name.size() - 6);
                g.name.resize(std::min<size_t>(g.name.size(), 31));
                groups.push_back(g);
                continue;
            }
            if (line.empty() || line[0] == '#') continue;
            if (groups.empty()) groups.push_back(Group{"all"});
            std::string u;
            for (size_t c = 0; c < line.size(); ++c) {
                if (line[c] != '\\' || c + 1 == line.size()) {
                    u += line[c];
                    continue;
                }
                const char e = line[++c];
                u += e == 'n' ? '\n' : e == 't' ? '\t' : e;
            }
            Job j;
            j.group = static_cast<int>(groups.size()) - 1;
            const char* effort = groups.back().think ? "high" : "none";
            tok.encode_with_special(std::string("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"") + effort + "\"}[/MODEL_SETTINGS][INST]" + u + "[/INST]",
                                    j.ids);
            max_ids = std::max(max_ids, static_cast<int>(j.ids.size()));
            j.number = static_cast<int>(jobs.size());
            groups.back().prompts++;
            jobs.push_back(std::move(j));
        }
    }
    if (jobs.empty()) return std::printf("FAIL no prompts in %s\n", prompts_file.c_str()), 1;

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    nano::PlanOptions po;
    po.trunk8 = true, po.head8 = true;
    po.trunk4 = static_cast<unsigned>(nano::parse_trunk4("gdp,dsa,dense,shared"));
    po.trunk4_file = t4file;
    po.h16_rows = chunk;
    po.moe_sparse = true, po.expert_s2 = true;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fo;
    fo.max_chunk = chunk;
    fo.slots = slots;
    fo.max_logit_rows = slots;
    fo.max_context = (max_ids + tokens + 4095) / 4096 * 4096;
    fo.step_rows = slots;
    fo.kv8 = true;
    fo.moe_sparse = true;
    fo.prompt_a8 = 2;
    fo.prompt_moe4 = true;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    const auto tl = Clock::now();
    auto wr = nano::load(std::move(*plan), **arena, stream->get());
    if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
    auto fr = nano::Forward::create(**wr, **arena, fo, stream->get());
    if (!fr) return std::printf("FAIL %s\n", fr.error().message.c_str()), 1;
    nano::Forward& F = **fr;
    std::printf("nano_expert_use: loaded in %.1f s, GPU arena %.2f GiB; %zu prompts in %zu groups, %d tokens each, %d at once, context %d\n",
                s_since(tl), (*arena)->device_used() / 1073741824.0, jobs.size(), groups.size(), tokens, slots, fo.max_context);
    std::fflush(stdout);

    constexpr int L = nano::kMoeLayers, E = nano::kExperts, K = nano::kExpertsPerToken;
    std::vector<uint32_t> counts(groups.size() * 2 * L * E, 0);
    auto at = [&](int g, int kind, int layer, int e) -> uint32_t& {
        return counts[((static_cast<size_t>(g) * 2 + kind) * L + layer) * E + e];
    };
    // The probe's rows: a prompt read counts for its job's group, a step's row r for row_group[r].
    int kind = 0, read_group = 0;
    std::vector<int> row_group;
    bool bad_id = false;
    // --trace: a row per position, its layers' choices as they come (a pass starts at MoE layer 0)
    struct TraceRow {
        int32_t prompt, group, kind;
        uint16_t e[L * K];
    };
    std::vector<TraceRow> trace;
    size_t pass_row = 0;
    int read_prompt = 0;
    std::vector<int> row_prompt;
    std::vector<int32_t> in_rows;        // --inputs: trace rows recorded, and their router inputs pass by pass
    std::vector<uint16_t> in_x;
    bool in_pass = false, in_bad = false;
    size_t in_at = 0;
    F.probe.router = [&](int moe, int, int n, const int32_t* rid, const float*) {
        if (moe < 0 || moe >= L) return;
        if (!trace_file.empty()) {
            if (moe == 0) {
                pass_row = trace.size();
                trace.resize(pass_row + static_cast<size_t>(n));
                for (int r = 0; r < n; ++r) {
                    TraceRow& t = trace[pass_row + static_cast<size_t>(r)];
                    t.prompt = kind == 0 ? read_prompt : row_prompt[static_cast<size_t>(r)];
                    t.group = kind == 0 ? read_group : row_group[static_cast<size_t>(r)];
                    t.kind = kind;
                }
                if (in_pass)
                    for (int r = 0; r < n; ++r) in_rows.push_back(static_cast<int32_t>(pass_row) + r);
            }
            for (int r = 0; r < n; ++r)
                for (int k = 0; k < K; ++k) trace[pass_row + static_cast<size_t>(r)].e[moe * K + k] = static_cast<uint16_t>(rid[r * K + k]);
        }
        for (int r = 0; r < n; ++r) {
            const int g = kind == 0 ? read_group : row_group[static_cast<size_t>(r)];
            for (int k = 0; k < K; ++k) {
                const int e = rid[r * K + k];
                if (e < 0 || e >= E) bad_id = true;
                else ++at(g, kind, moe, e);
            }
        }
    };

    if (!inputs_file.empty() && !trace_file.empty())
        F.probe.input = [&](int k, int, int n, const uint16_t* x, int ld, int width) {
            if (k != nano::kInLatDown || !in_pass || width != nano::kDim) return;   // the shortcut read's rows, the router's too
            in_x.resize(in_at + static_cast<size_t>(n) * nano::kDim);
            if (cudaStreamSynchronize(stream->get()) != cudaSuccess ||
                cudaMemcpy2D(in_x.data() + in_at, nano::kDim * 2, x, static_cast<size_t>(ld) * 2, nano::kDim * 2, static_cast<size_t>(n),
                             cudaMemcpyDeviceToHost) != cudaSuccess)
                in_bad = true;
            in_at = in_x.size();
        };

    struct Active {
        int slot = -1, group = 0, written = 0, number = 0;
        int32_t last = 0;
    };
    std::vector<Active> act;
    std::vector<int> free_slots;
    for (int s = slots - 1; s >= 0; --s) free_slots.push_back(s);
    const auto t0 = Clock::now();
    long long steps = 0;
    while (!jobs.empty() || !act.empty()) {
        while (!jobs.empty() && !free_slots.empty()) {   // reads first: their rows count for their group
            Job j = std::move(jobs.front());
            jobs.pop_front();
            const int s = free_slots.back();
            free_slots.pop_back();
            if (auto r = F.reset(s); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
            kind = 0, read_group = j.group, read_prompt = j.number, in_pass = false;
            if (auto r = F.run(s, j.ids, 1); !r) return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
            int32_t t = 0;
            if (auto r = F.argmax(std::span<int32_t>(&t, 1)); !r) return std::printf("FAIL argmax\n"), 1;
            groups[static_cast<size_t>(j.group)].prompt_rows += static_cast<long long>(j.ids.size());
            if (tokens > 0) act.push_back(Active{s, j.group, 0, j.number, t});
            else free_slots.push_back(s);
        }
        if (act.empty()) continue;
        std::vector<int> sl;
        std::vector<int32_t> ids, am(act.size());
        row_group.clear(), row_prompt.clear();
        for (const Active& a : act) sl.push_back(a.slot), ids.push_back(a.last), row_group.push_back(a.group), row_prompt.push_back(a.number);
        kind = 1, in_pass = static_cast<int>(in_rows.size()) < input_rows;
        if (auto r = F.step(sl, ids); !r) return std::printf("FAIL step: %s\n", r.error().message.c_str()), 1;
        if (auto r = F.argmax(am); !r) return std::printf("FAIL argmax\n"), 1;
        ++steps;
        for (size_t i = 0; i < act.size(); ++i) {
            act[i].last = am[i];
            groups[static_cast<size_t>(act[i].group)].written_rows++;
            act[i].written++;
        }
        for (size_t i = act.size(); i-- > 0;)   // a slot ends at </s> or after its tokens
            if (act[i].written >= tokens || act[i].last == 2) free_slots.push_back(act[i].slot), act.erase(act.begin() + static_cast<ptrdiff_t>(i));
    }
    if (bad_id) return std::printf("FAIL the router chose an expert outside 0..511\n"), 1;
    std::printf("recorded in %.1f s (%lld steps)\n", s_since(t0), steps);

    std::FILE* of = std::fopen(out_file.c_str(), "wb");
    if (!of) return std::printf("FAIL cannot write %s\n", out_file.c_str()), 1;
    const int32_t hdr[4] = {0x3155454E, static_cast<int32_t>(groups.size()), L, E};
    bool wok = std::fwrite(hdr, 4, 4, of) == 4;
    for (const Group& g : groups) {
        char name[32] = {};
        std::memcpy(name, g.name.data(), std::min<size_t>(g.name.size(), 31));
        const int32_t v[3] = {g.prompts, static_cast<int32_t>(g.prompt_rows), static_cast<int32_t>(g.written_rows)};
        wok = wok && std::fwrite(name, 1, 32, of) == 32 && std::fwrite(v, 4, 3, of) == 3;
    }
    wok = wok && std::fwrite(counts.data(), 4, counts.size(), of) == counts.size();
    wok = std::fclose(of) == 0 && wok;
    if (!wok) return std::printf("FAIL writing %s\n", out_file.c_str()), 1;
    if (!trace_file.empty()) {
        std::FILE* tf = std::fopen(trace_file.c_str(), "wb");
        const int32_t th[4] = {0x3154454E, L, K, static_cast<int32_t>(trace.size())};
        wok = tf && std::fwrite(th, 4, 4, tf) == 4 && std::fwrite(trace.data(), sizeof(TraceRow), trace.size(), tf) == trace.size();
        wok = tf && std::fclose(tf) == 0 && wok;
        if (!wok) return std::printf("FAIL writing %s\n", trace_file.c_str()), 1;
        std::printf("trace: %zu rows\n", trace.size());
    }
    if (F.probe.input) {
        if (in_bad || in_x.size() != in_rows.size() * L * nano::kDim)
            return std::printf("FAIL the routers' input rows: %zu values for %zu rows\n", in_x.size(), in_rows.size()), 1;
        std::FILE* xf = std::fopen(inputs_file.c_str(), "wb");
        const int32_t xh[4] = {0x3149454E, L, nano::kDim, static_cast<int32_t>(in_rows.size())};
        wok = xf && std::fwrite(xh, 4, 4, xf) == 4 && std::fwrite(in_rows.data(), 4, in_rows.size(), xf) == in_rows.size() &&
              std::fwrite(in_x.data(), 2, in_x.size(), xf) == in_x.size();
        wok = xf && std::fclose(xf) == 0 && wok;
        if (!wok) return std::printf("FAIL writing %s\n", inputs_file.c_str()), 1;
        std::printf("router inputs: %zu rows\n", in_rows.size());
    }
    for (const Group& g : groups)
        std::printf("  %-16s %s %3d prompts, %7lld prompt rows, %6lld written rows\n", g.name.c_str(), g.think ? "think" : "     ", g.prompts,
                    g.prompt_rows, g.written_rows);
    std::printf("PASS nano_expert_use: %s\n", out_file.c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
