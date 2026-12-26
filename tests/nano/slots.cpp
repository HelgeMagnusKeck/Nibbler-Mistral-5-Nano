// slots.cpp - nano_slots: decode steps of several slots at once on the whole model, timed, in both forms of the decode
// experts (Forward::moe_grouped: grouped by expert, or once per (row, rank) pair) alternating in one process (one
// load), and checked: every form must give the same tokens and logits bits, and slots fed the same prompt the same
// tokens. Each slot count runs two prompt sets: the same prompt in every slot and a different prompt per slot. A run
// is greedy MTP rounds of all slots together (draft of depth 1, then a verify step of 2 rows per slot, accept).
// Prints per (slots, set, form) the step / draft / round medians, and once per (slots, set) the step's expert reads:
// (row, rank) pairs against the distinct experts per MoE layer (the bytes each form reads from the expert weights).
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\nanomoed\bin\nano_slots.exe [--models dir] [--slots 1,4,8]
//      [--sets same,diff] [--forms 0,1,1,0] [--rounds 24] [--mtp-hot 32768] [--ctx 4096] [--logits 1] [--probe 1]
//      [--hot-fresh 1] [--moe-sparse 1 [--expert-s2 1 [--experts-host-gib G [--experts-cache-gib C]]]]
// --forms: 1 grouped, 0 per pair, in that order (A B B A); 10 + f: grouped with Forward::fuse = f (the fused small
// kernels, forward.h; 1 and 0 keep the fuse the forward started with); --logits 0: no logits digest (tokens only); --probe 0: no
// expert count (its run goes without graphs: leave it out under nsys); --hot-fresh 0: the drafts' ring of met ids
// (lever 46) not reset before each run, so later runs draft from what earlier ones met (a difference then says
// whether only the token counts moved or the tokens themselves). --moe-sparse 1: the weights and passes with
// moe_sparse (the server's option). --experts-host-gib G, --experts-cache-gib C: levers 58 and 60 (weights.h): the
// digests are those of a run without them.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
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
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        const size_t j = s.find(',', i);
        v.push_back(std::atoi(s.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str()));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return v;
}

const char* kQuestions[] = {
    "Write a C++ function that reverses a singly linked list in place, with a short explanation.",
    "Explain how a hash map handles collisions, and compare open addressing with chaining.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "What are the main causes of the French Revolution? Answer in a few paragraphs.",
    "Write a Python script that counts the words in a text file and prints the ten most common ones.",
    "Translate into German: The weather was cold, so we stayed inside and read books all afternoon.",
    "Write a formal letter to a landlord asking for a broken heating system to be repaired.",
    "Explain the difference between TCP and UDP and when each is the better choice.",
    "Write a Rust function that parses a comma-separated line of integers and returns their sum.",
    "Describe how photosynthesis works for a twelve-year-old.",
    "Write a SQL query that finds the five customers with the highest total order value last year.",
    "Give me a recipe for a vegetarian lasagna, with a shopping list.",
    "Write a JavaScript function that debounces another function, and show how to use it.",
    "Summarize the plot of a classic detective novel in your own words, without naming the book.",
    "Explain what a CUDA warp is and why divergence inside a warp costs time.",
    "Write a poem of eight lines about the sea at night.",
};
constexpr int kQuestionCount = static_cast<int>(sizeof kQuestions / sizeof kQuestions[0]);

// FNV-1a over 64-bit words: fast enough for the logits of every step.
struct Digest {
    uint64_t h = 1469598103934665603ull;
    void mix(const void* p, size_t bytes) {
        const auto* w = static_cast<const uint64_t*>(p);
        for (size_t i = 0; i < bytes / 8; ++i) h = (h ^ w[i]) * 1099511628211ull;
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = bytes / 8 * 8; i < bytes; ++i) h = (h ^ b[i]) * 1099511628211ull;
    }
};

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
#else   // the same folders as WSL sees them
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
#endif
    std::vector<int> slot_list = {1, 4, 8}, forms = {0, 1, 1, 0};
    std::vector<std::string> sets = {"same", "diff"};
    int rounds = 24, mtp_hot = 32768, ctx = 4096;
    bool logits = true, probe = true, hot_fresh = true;
    nano::PlanOptions po;
    po.trunk8 = true, po.head8 = true;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--models") models = v;
        else if (a == "--slots") slot_list = parse_list(v);
        else if (a == "--forms") forms = parse_list(v);
        else if (a == "--sets") {
            sets.clear();
            for (size_t p = 0; p < v.size();) {
                const size_t q = v.find(',', p);
                sets.push_back(v.substr(p, q == std::string::npos ? std::string::npos : q - p));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        }
        else if (a == "--rounds") rounds = std::atoi(v.c_str());
        else if (a == "--mtp-hot") mtp_hot = std::atoi(v.c_str());
        else if (a == "--ctx") ctx = std::atoi(v.c_str());
        else if (a == "--logits") logits = std::atoi(v.c_str()) != 0;
        else if (a == "--probe") probe = std::atoi(v.c_str()) != 0;
        else if (a == "--hot-fresh") hot_fresh = std::atoi(v.c_str()) != 0;
        else if (a == "--trunk8") po.trunk8 = std::atoi(v.c_str()) != 0;
        else if (a == "--head8") po.head8 = std::atoi(v.c_str()) != 0;
        else if (a == "--moe-sparse") po.moe_sparse = std::atoi(v.c_str()) != 0;
        else if (a == "--expert-s2") po.expert_s2 = std::atoi(v.c_str()) != 0;
        else if (a == "--experts-host-gib") po.experts_host = static_cast<uint64_t>(std::atof(v.c_str()) * 1073741824.0);
        else if (a == "--experts-cache-gib") po.experts_cache = static_cast<uint64_t>(std::atof(v.c_str()) * 1073741824.0);
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    const int S = *std::max_element(slot_list.begin(), slot_list.end());
    if (S < 1 || S > 32 || forms.empty() || rounds < 2) return std::printf("FAIL slots 1..32, forms, rounds >= 2\n"), 1;

    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(models, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    std::vector<std::vector<int32_t>> prompts(kQuestionCount);
    for (int q = 0; q < kQuestionCount; ++q) {
        const std::string t = std::string("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]") + kQuestions[q] + "[/INST]";
        tok.encode_with_special(t, prompts[static_cast<size_t>(q)]);
    }

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    po.mtp = true;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fo;
    fo.max_chunk = 128;
    fo.slots = S;
    fo.max_logit_rows = 2 * S;
    fo.max_context = ctx;
    fo.mtp = 1;
    fo.mtp_hot = mtp_hot;
    fo.moe_sparse = po.moe_sparse;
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
    std::printf("loaded in %.1f s; GPU arena %.2f GiB; trunk8 %d, head8 %d; %d slots, mtp 1, mtp_hot %d, context %d, %d rounds\n",
                ms_since(tl) / 1000, (*arena)->device_used() / 1073741824.0, po.trunk8, po.head8, S, mtp_hot, ctx, rounds);
    std::fflush(stdout);

    constexpr double kExpertBytes = static_cast<double>(nano::kExpertCodes + nano::kExpertScales);
    bool ok = true;
    std::vector<float> lg;
    for (const int ns : slot_list) {
        std::vector<int> slots(static_cast<size_t>(ns));
        for (int i = 0; i < ns; ++i) slots[static_cast<size_t>(i)] = i;
        for (const std::string& set : sets) {
            const bool same = set == "same";
            auto prompt_of = [&](int i) -> const std::vector<int32_t>& { return prompts[static_cast<size_t>(same ? 0 : i % kQuestionCount)]; };
            // One run: prompts, `rounds` MTP rounds of all slots; the tokens per slot and a digest. `probe_last`: the
            // last round's verify step with the router probe (no graph), counting pairs and distinct experts.
            struct Out {
                std::vector<std::vector<int32_t>> toks;
                uint64_t digest = 0;
                std::vector<double> step_ms, draft_ms, round_ms;
                double total_ms = 0;   // rounds after the first (round 0 may capture the graphs)
                long long total_toks = 0;   // their tokens
                long long pairs = 0, distinct = 0;
                int layers = 0;
            };
            auto one = [&](bool grouped, bool probe_last) -> Out {
                Out o;
                F.moe_grouped = grouped;
                o.toks.assign(static_cast<size_t>(ns), {});
                std::vector<int32_t> next(static_cast<size_t>(ns)), drafts(static_cast<size_t>(ns)), ids(static_cast<size_t>(2 * ns)),
                    amax(static_cast<size_t>(2 * ns));
                Digest d;
                // the drafts' ring of met ids (lever 46) lives across runs: without the reset a later run drafts other ids,
                // keeps other counts and the forms cannot be compared
                if (hot_fresh) F.hot_reset();
                for (int i = 0; i < ns; ++i) {
                    if (auto r = F.reset(i); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), o;
                    if (auto r = F.run(i, prompt_of(i), 1); !r) return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), o;
                    if (auto r = F.argmax(std::span<int32_t>(&next[static_cast<size_t>(i)], 1)); !r)
                        return std::printf("FAIL argmax: %s\n", r.error().message.c_str()), o;
                    o.toks[static_cast<size_t>(i)].push_back(next[static_cast<size_t>(i)]);
                }
                for (int r = 0; r < rounds; ++r) {
                    const bool probed = probe_last && r == rounds - 1;
                    if (probed)
                        F.probe.router = [&](int moe, int, int n, const int32_t* rid, const float*) {
                            if (moe < 0) return;
                            const std::set<int32_t> u(rid, rid + static_cast<size_t>(n) * nano::kExpertsPerToken);
                            o.pairs += static_cast<long long>(n) * nano::kExpertsPerToken;
                            o.distinct += static_cast<long long>(u.size());
                            ++o.layers;
                        };
                    const auto t0 = Clock::now();
                    if (auto e = F.draft(slots, next, 1, drafts); !e) return std::printf("FAIL draft: %s\n", e.error().message.c_str()), o;
                    const double dm = ms_since(t0);
                    for (int i = 0; i < ns; ++i) ids[static_cast<size_t>(2 * i)] = next[static_cast<size_t>(i)], ids[static_cast<size_t>(2 * i + 1)] = drafts[static_cast<size_t>(i)];
                    const auto t1 = Clock::now();
                    if (auto e = F.step(slots, ids, 2); !e) return std::printf("FAIL step: %s\n", e.error().message.c_str()), o;
                    const double sm = ms_since(t1);
                    if (auto e = F.argmax(amax); !e) return std::printf("FAIL argmax: %s\n", e.error().message.c_str()), o;
                    long long got = 0;
                    for (int i = 0; i < ns; ++i) {
                        auto& t = o.toks[static_cast<size_t>(i)];
                        const int32_t y0 = amax[static_cast<size_t>(2 * i)];
                        t.push_back(y0);
                        int keep = 1;
                        next[static_cast<size_t>(i)] = y0;
                        if (y0 == drafts[static_cast<size_t>(i)]) {
                            keep = 2;
                            next[static_cast<size_t>(i)] = amax[static_cast<size_t>(2 * i + 1)];
                            t.push_back(next[static_cast<size_t>(i)]);
                        }
                        got += keep;
                        if (auto e = F.accept(i, keep); !e) return std::printf("FAIL accept: %s\n", e.error().message.c_str()), o;
                    }
                    const double rm = ms_since(t0);
                    if (probed) F.probe = {};
                    else {
                        o.step_ms.push_back(sm), o.draft_ms.push_back(dm), o.round_ms.push_back(rm);
                        if (r > 0) o.total_ms += rm, o.total_toks += got;
                    }
                    if (logits) {
                        lg.resize(static_cast<size_t>(2 * ns) * nano::kVocab);
                        cudaMemcpy(lg.data(), F.logits(), lg.size() * 4, cudaMemcpyDeviceToHost);
                        d.mix(lg.data(), lg.size() * 4);
                    }
                }
                for (const auto& t : o.toks) d.mix(t.data(), t.size() * 4);
                o.digest = d.h;
                return o;
            };
            uint64_t ref_digest = 0;
            std::vector<std::vector<int32_t>> ref_toks;
            // every slot's tokens agree as far as the shorter of the two goes (runs that took other drafts)
            auto prefix_same = [](const std::vector<std::vector<int32_t>>& a, const std::vector<std::vector<int32_t>>& b) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i) {
                    const size_t n = std::min(a[i].size(), b[i].size());
                    if (!std::equal(a[i].begin(), a[i].begin() + static_cast<std::ptrdiff_t>(n), b[i].begin())) return false;
                }
                return true;
            };
            const int fuse0 = F.fuse;
            for (size_t k = 0; k < forms.size(); ++k) {
                const bool grouped = forms[k] != 0;
                F.fuse = forms[k] >= 10 ? forms[k] - 10 : fuse0;
                const Out o = one(grouped, false);
                if (forms[k] >= 10) std::printf("(fuse %d) ", F.fuse);
                if (o.toks.empty() || o.step_ms.empty()) return 1;
                size_t toks = 0;
                for (const auto& t : o.toks) toks += t.size() - 1;   // after the prompt's token
                const double tps = static_cast<double>(o.total_toks) * 1000.0 / o.total_ms;   // all slots, rounds after the first
                std::printf("slots %2d %s %-8s: step median %7.2f ms (min %7.2f), draft %6.2f, round %7.2f; %.2f tokens per slot and round, "
                            "about %.1f tok/s in all; digest %016llx\n",
                            ns, set.c_str(), grouped ? "grouped" : "per-pair", median(o.step_ms),
                            *std::min_element(o.step_ms.begin(), o.step_ms.end()), median(o.draft_ms), median(o.round_ms),
                            static_cast<double>(toks) / (static_cast<double>(rounds) * ns), tps, static_cast<unsigned long long>(o.digest));
                std::fflush(stdout);
                if (k == 0) {
                    ref_digest = o.digest, ref_toks = o.toks;
                } else if (o.digest != ref_digest || o.toks != ref_toks) {
                    std::printf("FAIL slots %d %s: form %s differs from the first run (%s)\n", ns, set.c_str(), grouped ? "grouped" : "per-pair",
                                o.toks == ref_toks ? "logits bits" : prefix_same(o.toks, ref_toks) ? "token counts only: other drafts taken" : "tokens");
                    ok = false;
                }
                if (same)
                    for (int i = 1; i < ns; ++i)
                        if (o.toks[static_cast<size_t>(i)] != o.toks[0]) {
                            std::printf("FAIL slots %d same: slot %d's tokens differ from slot 0's\n", ns, i);
                            ok = false;
                            break;
                        }
            }
            // the expert reads of one verify step (the last round of a grouped run, through the probe)
            if (!probe) continue;
            const Out p = one(true, true);
            if (p.layers > 0)
                std::printf("slots %2d %s expert reads of a verify step (%d rows, %d MoE layers): %lld pairs, %lld distinct experts (%.1f %%): "
                            "per pair %.2f GiB, grouped %.2f GiB\n",
                            ns, set.c_str(), 2 * ns, p.layers, p.pairs, p.distinct, 100.0 * p.distinct / p.pairs,
                            p.pairs * kExpertBytes / 1073741824.0, p.distinct * kExpertBytes / 1073741824.0);
            if (!p.toks.empty() && p.toks != ref_toks && !p.toks[0].empty()) {
                std::printf("FAIL slots %d %s: the probed run's tokens differ (%s)\n", ns, set.c_str(),
                            prefix_same(p.toks, ref_toks) ? "token counts only: other drafts taken" : "tokens");
                ok = false;
            }
            std::fflush(stdout);
        }
    }
    if (auto c = F.expert_cache_counts(); po.experts_cache && c)
        std::printf("expert cache: %llu host experts used, %llu brought, %llu read in place\n", c->used[0] + c->used[1],
                    c->brought[0] + c->brought[1], c->in_place[0] + c->in_place[1]);
    std::printf("%s: every form gives the same tokens%s\n", ok ? "PASS" : "FAIL", logits ? " and logits bits" : "");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
