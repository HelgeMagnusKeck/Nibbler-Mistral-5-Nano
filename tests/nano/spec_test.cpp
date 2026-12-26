// spec_test.cpp - nano_spec_test: sampled drafts (EngineOptions::mtp_sample, lever 18): the text must be distributed
// exactly as without drafts.
// 1. On the CPU, always: a small made-up model (6 tokens, a row of its own per two tokens of context) and a draft head
// that is near it or far from it, through the real Sampler (sample.h draft() and choose() / choose_from()) in the
// engine's round (up to 3 drafts, fed or not by the head's own certainty, cut at the first refused one). The 4-token
// texts of 400,000 seeds per setting (temperature, top-k, top-p, min-p, penalties) against their exact probabilities,
// computed here from the rows: chi-square. The kept drafts against sum min(p, q), the most any rule can keep. And the
// same with a fault on purpose, a draft fed only when it is the head's first choice: the test must see it.
// 2. --engine 1: two engines, the option off and on: --n short sampled requests each (seeds apart), their texts' counts
// against each other (two-sample chi-square), greedy requests among them with the same tokens, a seed twice the same
// text. A truncated model by default (the head never agrees with it: refused drafts), --blocks 40 the whole one, in
// start-nano.ps1 -Best's K8 forms.
// 3. --texts FILE [--gen N] [--reps R]: the prompts of FILE (one per line, \n and \t escaped; a # line begins a group),
// --gen tokens each at temperature 1, min-p 0.005, R seeds: drafts kept and tokens per round by group, both engines.
// Exit 0/1.
// Run: build\<name>\bin\nano_spec_test.exe
//      pwsh -File tools\gpu.ps1 -TimeoutSec 200 build\<name>\bin\nano_spec_test.exe --engine 1 [--blocks 40] [--n 1500]
//      [--mtp 1] [--mtp-auto 0] [--copy 0] [--texts FILE] [--gen 200] [--reps 1] [--models dir]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "src/nano/engine.h"
#include "src/nano/sample.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;
using nano::DraftQ;
using nano::Sampler;
using nano::SampleParams;

int failures = 0;
void check(bool ok, const std::string& what) {
    failures += ok ? 0 : 1;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// a chi-square value with df degrees of freedom as a standard normal one (Wilson and Hilferty's cube root)
double as_z(double x2, int df) {
    const double v = 2.0 / (9.0 * df);
    return (std::cbrt(x2 / df) - (1.0 - v)) / std::sqrt(v);
}

// ---- 1. the made-up model ----
constexpr int kV = 6, kLen = 4;

double unit(uint64_t x) {   // a fixed number in [0, 1) for a key
    x = (x + 0x632BE59BD9B4E019ull) * 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 29)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 32)) * 0x94D049BB133111EBull;
    return static_cast<double>((x ^ (x >> 31)) >> 11) * (1.0 / 9007199254740992.0);
}
using Row = std::array<float, kV>;
Row model_row(int a, int b) {
    Row r;
    for (int i = 0; i < kV; ++i) r[static_cast<size_t>(i)] = static_cast<float>(5.0 * unit(static_cast<uint64_t>(1 + i + 10 * b + 100 * a)));
    return r;
}
// The head's row for the token after (a, b) as draft `depth`: the model's plus an error of its own; one token far below.
Row head_row(int a, int b, int depth, double err) {
    Row r = model_row(a, b);
    for (int i = 0; i < kV; ++i)
        r[static_cast<size_t>(i)] += static_cast<float>(err * (unit(static_cast<uint64_t>(5000 + i + 10 * b + 100 * a + 1000 * depth)) - 0.5));
    r[static_cast<size_t>((a + b + depth) % kV)] -= 9.0f;
    return r;
}

// The probabilities a token is drawn by after `history`, computed plainly (sample.h's order: penalties, temperature,
// top-k, top-p, min-p).
std::array<double, kV> exact(const Row& row, const SampleParams& p, const std::vector<int32_t>& history) {
    std::array<double, kV> z{}, out{};
    for (int i = 0; i < kV; ++i) z[static_cast<size_t>(i)] = row[static_cast<size_t>(i)];
    if (p.penalized())
        for (int i = 0; i < kV; ++i) {
            int c = 0;
            for (size_t h = history.size() - std::min(history.size(), static_cast<size_t>(p.last_n)); h < history.size(); ++h) c += history[h] == i;
            double& v = z[static_cast<size_t>(i)];
            if (c > 0) v = (v > 0 ? v / p.repetition : v * p.repetition) - c * p.frequency - p.presence;
        }
    std::array<int, kV> order{};
    for (int i = 0; i < kV; ++i) order[static_cast<size_t>(i)] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return z[static_cast<size_t>(a)] > z[static_cast<size_t>(b)]; });
    int keep = p.top_k > 0 ? std::min(kV, p.top_k) : kV;
    std::array<double, kV> w{};
    double sum = 0;
    for (int i = 0; i < keep; ++i) sum += w[static_cast<size_t>(i)] = std::exp((z[static_cast<size_t>(order[static_cast<size_t>(i)])] - z[static_cast<size_t>(order[0])]) / p.temperature);
    if (p.top_p < 1.0f) {
        double acc = 0;
        for (int i = 0; i < keep; ++i)
            if ((acc += w[static_cast<size_t>(i)] / sum) >= p.top_p) keep = i + 1;
    }
    while (keep > 1 && w[static_cast<size_t>(keep - 1)] < p.min_p) --keep;
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += w[static_cast<size_t>(i)];
    for (int i = 0; i < keep; ++i) out[static_cast<size_t>(order[static_cast<size_t>(i)])] = w[static_cast<size_t>(i)] / tot;
    return out;
}

struct Setting {
    const char* name;
    SampleParams p;
    int drafts;
    double err;      // the head's error
    double sure;     // a draft is fed (and the next one made) while the chance by the head's first choices stays above
    bool fault;      // feed a draft only when it is the head's first choice
};

void made_up(const Setting& s, int seeds) {
    std::map<std::array<int32_t, kLen>, int64_t> seen;
    Sampler smp;
    std::vector<DraftQ> dq(3);
    int64_t fed_n = 0, kept_n = 0;
    double most = 0;   // sum min(p, q) over the drafts tested
    SampleParams p = s.p;
    for (int seed = 0; seed < seeds; ++seed) {
        p.seed = static_cast<uint64_t>(seed) * 7919 + 13;
        std::vector<int32_t> h = {1, 4};
        auto choose = [&](const DraftQ* q) {
            const Row row = model_row(h[h.size() - 2], h[h.size() - 1]);
            const uint32_t at = static_cast<uint32_t>(h.size());
            if (p.penalized() || seed % 2) return smp.choose(row, p, h, at, q);
            // the GPU's candidates as the engine hands them over: any order, top-p's sum with them
            std::array<int32_t, kV> ids{};
            std::array<float, kV> v{};
            float m = row[0];
            for (float x : row) m = std::max(m, x);
            double sum = 0;
            for (int i = 0; i < kV; ++i) {
                const size_t j = static_cast<size_t>((i * 5 + 2) % kV);
                ids[static_cast<size_t>(i)] = static_cast<int32_t>(j), v[static_cast<size_t>(i)] = row[j];
                sum += std::exp((static_cast<double>(row[j]) - m) / p.temperature);
            }
            return smp.choose_from(v, ids, m, p.top_p < 1.0f && p.top_k <= 0 ? sum : -1.0, p, at, q);
        };
        h.push_back(choose(nullptr));
        while (h.size() < 2 + kLen) {
            std::vector<int32_t> d;
            double chance = 1;
            for (int k = 0; k < s.drafts; ++k) {
                const int32_t b = d.empty() ? h.back() : d.back(), a = d.empty() ? h[h.size() - 2] : d.size() == 1 ? h.back() : d[d.size() - 2];
                const Row row = head_row(a, b, k, s.err);
                std::array<int32_t, kV> ids{};
                float m = row[0];
                for (int i = 0; i < kV; ++i) ids[static_cast<size_t>(i)] = i, m = std::max(m, row[static_cast<size_t>(i)]);
                double top = 0;
                for (float x : row) top += std::exp(static_cast<double>(x - m));
                chance /= top;
                if (chance < s.sure) break;
                const int32_t t = smp.draft(row, ids, m, p, static_cast<uint32_t>(h.size()) + static_cast<uint32_t>(k), k, dq[static_cast<size_t>(k)]);
                if (s.fault && t != dq[static_cast<size_t>(k)].top) break;
                d.push_back(t);
            }
            for (size_t k = 0; k <= d.size() && h.size() < 2 + kLen; ++k) {
                const DraftQ* q = k < d.size() ? &dq[k] : nullptr;
                if (q) {
                    const auto pe = exact(model_row(h[h.size() - 2], h[h.size() - 1]), p, h);
                    for (int i = 0; i < kV; ++i) most += std::min(pe[static_cast<size_t>(i)], q->at(i));
                }
                const int32_t id = choose(q);
                h.push_back(id);
                if (!q) break;
                ++fed_n, kept_n += id == d[k];
                if (id != d[k]) break;
            }
        }
        ++seen[{h[2], h[3], h[4], h[5]}];
    }
    // the texts' exact probabilities; those expected less than 10 times together
    double x2 = 0, rare = 0, tv = 0;
    int64_t rare_seen = 0;
    int cells = 0, impossible = 0;
    std::array<int32_t, kLen> t{};
    for (t[0] = 0; t[0] < kV; ++t[0])
        for (t[1] = 0; t[1] < kV; ++t[1])
            for (t[2] = 0; t[2] < kV; ++t[2])
                for (t[3] = 0; t[3] < kV; ++t[3]) {
                    std::vector<int32_t> h = {1, 4};
                    double pr = 1;
                    for (int32_t x : t) pr *= exact(model_row(h[h.size() - 2], h[h.size() - 1]), p, h)[static_cast<size_t>(x)], h.push_back(x);
                    const auto it = seen.find(t);
                    const int64_t n = it == seen.end() ? 0 : it->second;
                    const double e = pr * seeds;
                    tv += 0.5 * std::fabs(static_cast<double>(n) - e) / seeds;
                    impossible += pr == 0 && n > 0;
                    if (e < 10) {
                        rare += e, rare_seen += n;
                        continue;
                    }
                    x2 += (static_cast<double>(n) - e) * (static_cast<double>(n) - e) / e;
                    ++cells;
                }
    if (rare >= 10) x2 += (static_cast<double>(rare_seen) - rare) * (static_cast<double>(rare_seen) - rare) / rare, ++cells;
    const double z = as_z(x2, cells - 1);
    const double zk = fed_n > 0 ? (static_cast<double>(kept_n) - most) / std::sqrt(std::max(1.0, most * (1 - most / static_cast<double>(fed_n)))) : 0;
    const std::string line = std::format("{}: {} texts, {} cells, chi-square {:.0f} (z {:+.2f}), total variation {:.4f}; {} drafts tested, kept {:.4f}, sum min(p, q) {:.4f}",
                                         s.name, seeds, cells, x2, z, tv, fed_n, static_cast<double>(kept_n) / std::max<double>(1, static_cast<double>(fed_n)),
                                         most / std::max<double>(1, static_cast<double>(fed_n)));
    if (s.fault) check(z > 20, line + " (the fault is seen)");
    else check(std::fabs(z) < 4 && impossible == 0 && std::fabs(zk) < 4 && fed_n > seeds / 10, line);
}

void cpu_part() {
    auto params = [](float T, int k, float top_p, float min_p) {
        SampleParams p;
        p.temperature = T, p.top_k = k, p.top_p = top_p, p.min_p = min_p;
        return p;
    };
    SampleParams pen = params(1.1f, 5, 0.9f, 0.0f);
    pen.presence = 0.4f, pen.frequency = 0.3f, pen.repetition = 1.2f, pen.last_n = 3;
    const Setting sets[] = {
        {"temperature 1, 1 draft", params(1.0f, 0, 1.0f, 0.0f), 1, 2.0, 0.0, false},
        {"temperature 1, 3 drafts, fed by the head's certainty", params(1.0f, 0, 1.0f, 0.0f), 3, 2.0, 0.2, false},
        {"temperature 0.7, min-p 0.05, 2 drafts", params(0.7f, 0, 1.0f, 0.05f), 2, 2.0, 0.0, false},
        {"top-k 4, 3 drafts", params(1.0f, 4, 1.0f, 0.0f), 3, 3.0, 0.1, false},
        {"top-p 0.8, 2 drafts", params(1.2f, 0, 0.8f, 0.0f), 2, 2.0, 0.0, false},
        {"penalties, top-k 5, top-p 0.9, 3 drafts", pen, 3, 2.0, 0.1, false},
        {"a head far off, 3 drafts", params(1.0f, 0, 1.0f, 0.0f), 3, 12.0, 0.0, false},
        {"FAULT: only the first choice fed, 1 draft", params(1.0f, 0, 1.0f, 0.0f), 1, 2.0, 0.0, true},
    };
    for (const Setting& s : sets) made_up(s, 400000);
    // greedy: a draft's distribution changes nothing
    Sampler smp;
    DraftQ q;
    SampleParams g = params(0.0f, 0, 1.0f, 0.0f), one = params(1.0f, 0, 1.0f, 0.0f);
    bool same = true;
    for (int i = 0; i < 36; ++i) {
        const Row r = model_row(i / kV, i % kV), hr = head_row(i / kV, i % kV, 0, 3.0);
        const std::array<int32_t, kV> ids = {0, 1, 2, 3, 4, 5};
        smp.draft(hr, ids, *std::max_element(hr.begin(), hr.end()), one, 9, 0, q);
        same = same && smp.choose(r, g, {}, 9, &q) == smp.choose(r, g, {}, 9);
    }
    check(same, "temperature 0: the largest logit, whatever the draft");
}

// ---- 2 and 3. engines ----
class CountSink final : public Sink {
public:
    void progress(const Progress&) override {}
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo>) override { out.insert(out.end(), ids.begin(), ids.end()); }
    void done(Finish f) override {
        std::lock_guard lock(mu_);
        fin = f, finished = true;
        cv_.notify_all();
    }
    bool wait() {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(100), [&] { return finished; });
    }
    std::vector<int32_t> out;   // the launch thread's until done()
    Finish fin;
    bool finished = false;

private:
    std::mutex mu_;
    std::condition_variable cv_;
};

struct Ask {
    const std::vector<int32_t>* ids;
    Sampling sp;
    int max_tokens;
};

struct Got {
    std::vector<int32_t> text;
    int64_t offered = 0, kept = 0;   // drafts
};

// All of `asks`, at most `at_once` in the engine at a time; their texts in order.
bool run_all(Engine& E, const std::vector<Ask>& asks, size_t at_once, std::vector<Got>& got) {
    got.clear();
    for (size_t a = 0; a < asks.size(); a += at_once) {
        const size_t e = std::min(asks.size(), a + at_once);
        std::vector<std::unique_ptr<CountSink>> sinks;
        for (size_t i = a; i < e; ++i) {
            RequestSpec r;
            r.ids = *asks[i].ids, r.sampling = asks[i].sp, r.max_tokens = asks[i].max_tokens;
            sinks.push_back(std::make_unique<CountSink>());
            if (auto id = E.submit(r, sinks.back().get()); !id) return std::printf("FAIL submit: %s\n", id.error().message.c_str()), std::exit(1), false;
        }
        for (size_t i = a; i < e; ++i) {
            CountSink& s = *sinks[i - a];
            if (!s.wait() || s.fin.reason == FinishReason::error) return std::printf("FAIL request %zu: %s\n", i, s.fin.error ? s.fin.error : "no end"), std::exit(1), false;
            got.push_back({s.out, s.fin.draft_n, s.fin.draft_accepted});
        }
    }
    return true;
}

// Two sets of texts from one distribution? The texts seen fewer than 10 times in both together share a cell.
void same_texts(const std::string& what, const std::vector<Got>& a, const std::vector<Got>& b) {
    std::map<std::vector<int32_t>, std::array<double, 2>> n;
    for (const Got& g : a) n[g.text][0] += 1;
    for (const Got& g : b) n[g.text][1] += 1;
    std::array<double, 2> rare{};
    double x2 = 0, tv = 0;
    int cells = 0;
    const double na = static_cast<double>(a.size()), nb = static_cast<double>(b.size());
    auto add = [&](const std::array<double, 2>& c) {
        const double d = c[0] * std::sqrt(nb / na) - c[1] * std::sqrt(na / nb);
        x2 += d * d / (c[0] + c[1]), ++cells;
    };
    for (const auto& [t, c] : n) {
        tv += 0.5 * std::fabs(c[0] / na - c[1] / nb);
        if (c[0] + c[1] < 10) rare[0] += c[0], rare[1] += c[1];
        else add(c);
    }
    if (rare[0] + rare[1] >= 10) add(rare);
    const double z = cells > 1 ? as_z(x2, cells - 1) : 0;
    check(cells > 2 && z < 4, std::format("{}: {} and {} texts, {} different, {} cells, chi-square {:.1f} (z {:+.2f}), total variation {:.3f}", what, a.size(), b.size(),
                                          n.size(), cells, x2, z, tv));
}

int engine_part(int argc, char** argv) {
    nano::EngineOptions o;
    o.max_context = 1024;
    o.prompt_chunk = 512;
    o.end_block = 2;
    o.slots = 8;
    o.mtp = 1;
    int n = 300, gen = 200, reps = 1;
    std::string file;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--models") o.model_dir = v;
        else if (a == "--blocks") o.end_block = std::atoi(v.c_str());
        else if (a == "--n") n = std::atoi(v.c_str());
        else if (a == "--mtp") o.mtp = std::atoi(v.c_str());
        else if (a == "--mtp-auto") o.mtp_auto = v != "0";
        else if (a == "--copy") o.copy = std::atoi(v.c_str());
        else if (a == "--texts") file = v;
        else if (a == "--gen") gen = std::atoi(v.c_str());
        else if (a == "--reps") reps = std::atoi(v.c_str());
    }
    const bool whole = o.end_block >= 40;
    if (whole) o.trunk8 = o.head8 = o.kv8 = o.moe_sparse = o.prompt_moe4 = true, o.prompt_a8 = 2, o.mtp_hot = 32768, o.slots = 8;
    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(o.model_dir, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    auto chat = [&](const std::string& t) {
        std::vector<int32_t> ids;
        tok.encode_with_special("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]" + t + "[/INST]", ids);
        return ids;
    };
    const std::vector<int32_t> story = chat("Begin a story about a lighthouse. Write only the first sentence."),
                               count = chat("Repeat this line five times: red blue green red blue yellow red blue green red blue yellow");
    struct Prompt {
        std::vector<int32_t> ids;
        int group;
    };
    std::vector<Prompt> prompts;
    int groups = 0;
    if (!file.empty()) {
        std::FILE* f = std::fopen(file.c_str(), "rb");
        if (!f) return std::printf("FAIL cannot open %s\n", file.c_str()), 1;
        std::string line;
        for (int c; (c = std::fgetc(f)) != EOF;) {
            if (c != '\n') {
                if (c == '\r') continue;
                if (!line.empty() && line.back() == '\\' && (c == 'n' || c == 't')) line.back() = c == 'n' ? '\n' : '\t';
                else line += static_cast<char>(c);
                continue;
            }
            if (!line.empty() && line[0] == '#') ++groups;
            else if (!line.empty()) prompts.push_back({chat(line), std::max(0, groups - 1)});
            line.clear();
        }
        std::fclose(f);
    }
    auto sampled = [](float T, int k, float min_p, uint64_t seed) {
        Sampling s;
        s.temperature = T, s.top_p = 1.0f, s.top_k = k, s.min_p = min_p, s.seed = seed;
        return s;
    };
    Sampling greedy;
    greedy.temperature = 0.0f;
    // per engine: the short texts by top-k (the row read whole on the host) and, on the whole model, by min-p (the GPU's
    // candidates); a greedy request in every eighth place; the long texts
    std::vector<Got> by_k[2], by_p[2], again[2], longs[2];
    for (int on = 0; on < 2; ++on) {
        o.mtp_sample = on != 0;
        const auto t0 = std::chrono::steady_clock::now();
        auto e = nano::open_engine(o);
        if (!e) return std::printf("FAIL open: %s\n", e.error().message.c_str()), 1;
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t s0 = on ? 1000000 : 1;
        std::vector<Ask> asks;
        for (int i = 0; i < n; ++i) asks.push_back(i % 8 == 7 ? Ask{&story, greedy, 12} : Ask{&story, sampled(1.0f, 2, 0.0f, s0 + static_cast<uint64_t>(i)), 4});
        if (!run_all(**e, asks, 24, by_k[on])) return 1;
        if (whole) {
            for (int i = 0; i < 2 * n; ++i) asks.push_back(Ask{&story, sampled(1.0f, 0, 0.12f, s0 + 100000 + static_cast<uint64_t>(i)), 5});
            asks.erase(asks.begin(), asks.begin() + n);
            if (!run_all(**e, asks, 24, by_p[on])) return 1;
        }
        // one seed twice, alone (the count: text that repeats, so copy windows run too with --copy)
        asks.assign(4, Ask{&count, sampled(1.0f, 0, 0.05f, 42), 40});
        asks[2].sp.seed = asks[3].sp.seed = 43;
        if (!run_all(**e, asks, 1, again[on])) return 1;
        const auto t2 = std::chrono::steady_clock::now();
        if (!prompts.empty()) {
            asks.clear();
            for (size_t i = 0; i < prompts.size() * static_cast<size_t>(reps); ++i)
                asks.push_back(Ask{&prompts[i % prompts.size()].ids, sampled(1.0f, 0, 0.005f, 77 + i), gen});
            if (!run_all(**e, asks, static_cast<size_t>(o.slots), longs[on])) return 1;
        }
        const auto t3 = std::chrono::steady_clock::now();
        auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        std::printf("mtp_sample %d: load %.1f s, short texts %.1f s, long texts %.1f s\n", on, secs(t0, t1), secs(t1, t2), secs(t2, t3));
        auto line = [](const char* what, const std::vector<Got>& g, auto in) {
            int64_t off = 0, kept = 0, toks = 0, texts = 0;   // toks: those written in rounds (all but each text's first)
            for (size_t i = 0; i < g.size(); ++i)
                if (in(i)) off += g[i].offered, kept += g[i].kept, toks += static_cast<int64_t>(g[i].text.size()) - 1, ++texts;
            if (off > 0)
                std::printf("  %s: %lld texts, %lld tokens, %lld drafts, kept %.4f, %.4f tokens per round\n", what, static_cast<long long>(texts), static_cast<long long>(toks),
                            static_cast<long long>(off), static_cast<double>(kept) / static_cast<double>(off), static_cast<double>(toks) / static_cast<double>(toks - kept));
        };
        line("top-k 2, sampled", by_k[on], [](size_t i) { return i % 8 != 7; });
        line("min-p 0.12", by_p[on], [](size_t) { return true; });
        line("the repeated line", again[on], [](size_t) { return true; });
        for (int g = 0; g < std::max(1, groups); ++g)
            line(std::format("long texts, group {}", g + 1).c_str(), longs[on], [&](size_t i) { return prompts[i % prompts.size()].group == g; });
    }
    auto split = [](const std::vector<Got>& all, bool gr) {
        std::vector<Got> t;
        for (size_t i = 0; i < all.size(); ++i)
            if ((i % 8 == 7) == gr) t.push_back(all[i]);
        return t;
    };
    const auto g0 = split(by_k[0], true), g1 = split(by_k[1], true);
    bool same = !g0.empty();
    for (const Got& g : g0) same = same && g.text == g0[0].text;
    for (const Got& g : g1) same = same && g.text == g0[0].text;
    check(same, std::format("{} and {} greedy requests among them: all the same tokens", g0.size(), g1.size()));
    same_texts("top-k 2, the option off and on", split(by_k[0], false), split(by_k[1], false));
    if (whole) same_texts("min-p 0.12, the option off and on", by_p[0], by_p[1]);
    // with copies the windows' widths follow the measured times, so with the option on where the drafts lie, and with them
    // the text of a seed, may change from run to run
    if (o.copy == 0 && !o.mtp_auto) check(again[1][0].text == again[1][1].text && again[1][2].text == again[1][3].text, "the option on: one seed twice, the same text");
    check(again[0][0].text == again[0][1].text && again[0][2].text == again[0][3].text, "the option off: one seed twice, the same text");
    if (whole) {
        int64_t kept = 0;
        for (const Got& g : by_p[1]) kept += g.kept;
        check(kept > 0, "drafts were kept with the option on");
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool engine = false;
    for (int i = 1; i + 1 < argc; ++i) engine = engine || (std::string(argv[i]) == "--engine" && std::string(argv[i + 1]) != "0");
    if (engine) {
        if (engine_part(argc, argv) != 0) return 1;
    } else {
        cpu_part();
    }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
