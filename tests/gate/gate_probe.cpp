// gate_probe.cpp - checks of the quality gate's tooling (design A7) and the measurements behind its bounds
// (tests/gate/README.md "Audit"). Loads the model: run through tools\gpu.ps1.
//
//   gate_probe identity [--stage 1|gdn,attn,..]
//       Score mode against the decode path, teacher-forced: every position of a few documents of G (one past 4,096
//       tokens: two chunks and QSA selection) is read by Core::score and by decode windows of 32 rows (and the first
//       64 positions of one document by single steps). Per position the score row must be the decode logits' row
//       bit for bit: the same top-256 ids in the same order, top_lp[k] == f32(z[id_k] - L) for one L, next_lp ==
//       f32(z[next] - L), the outside mass from the same L. Then every document scored again after the others, with
//       its own routed experts forced, must give the same bits (fresh state per document; forced routing is exact).
//   gate_probe trace <out dir> [--stage ..] [--null [n]] [--fakeq parts] [--ref <trace dir>] [--force <trace dir>] [--docs a,b] [--max n]
//       The decode path's debug pass token by token over a few documents (the default set below): writes
//       <out>/trace.bin (a score file of compare.py's format, one set "trace"; with --ref the gather of the
//       reference's ids) and <out>/trace.side (routing and streams). --force replays the reference's routed experts
//       (forced routing, step_debug), so only the arithmetic differs. tools/gate/probe.py reads both.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/json/json.h"

using namespace fp4;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int K = engine::kScoreTop;
constexpr int V = engine::kVocab;
// streams kept per position in trace.side: after layers 1, 5, 10, 20, 30, 40 (index into DebugResult::streams)
constexpr int kTapLayers[] = {1, 5, 10, 20, 30, 40};
constexpr int kTaps = 6, kW = 8192;

double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool read_all(const std::filesystem::path& p, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

struct Doc {
    std::string name;
    std::vector<int32_t> tokens;
    int prompt = 0;   // prompt tokens; positions >= prompt - 1 predict Basalt's output
};

bool load_doc(const std::string& rel, Doc& d, size_t max_tokens = 0) {
    std::string text;
    json::Document j;
    json::ParseOptions po;
    po.max_nodes = 1u << 24;
    if (!read_all(std::filesystem::path(FP4_REPO_DIR) / "tests/golden/basalt" / (rel + ".json"), text) || !j.parse(text, po)) {
        std::printf("ERROR: cannot read %s\n", rel.c_str());
        return false;
    }
    d.name = rel;
    for (const auto& v : j.root()["prompt"]["token_ids"].items()) d.tokens.push_back(static_cast<int32_t>(v.as_int64()));
    d.prompt = static_cast<int>(d.tokens.size());
    if (const json::Value* o = j.root().find("output"))
        if (const json::Value* t = o->find("token_ids"))
            for (const auto& v : t->items()) d.tokens.push_back(static_cast<int32_t>(v.as_int64()));
    if (max_tokens && d.tokens.size() > max_tokens) d.tokens.resize(max_tokens);
    return !d.tokens.empty();
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= s.size()) {
        const size_t b = std::min(s.find(',', a), s.size());
        if (b > a) out.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return out;
}

std::unique_ptr<engine::Core> open(bool score, bool debug, int stage, int max_context) {
    engine::CoreOptions o;
    o.slots = 1;
    o.max_context = (max_context + 255) / 256 * 256;
    o.kv_gib = 0.5;
    o.drafter = false;
    o.verbose = false;
    o.score = score;
    o.debug = debug;
    o.stage2 = stage;
    std::string err;
    engine::Core::pin_launch_thread();
    auto core = engine::Core::open(o, &err);
    if (!core) std::printf("ERROR: %s\n", err.c_str());
    return core;
}

int parse_stage(const std::string& v) {
    if (v == "1") return 0;
    if (v == "2") return static_cast<int>(engine::kStageAvailable);
#ifdef _MSC_VER
    _putenv_s("NIBBLER_STAGE2", v.c_str());
#else
    setenv("NIBBLER_STAGE2", v.c_str(), 1);
#endif
    return static_cast<int>(engine::stage2_from_env());
}

// ------------------------------------------------------------------------------------------------ identity

struct RowCheck {
    long rows = 0, ids_bad = 0, lp_bad = 0, next_bad = 0, rest_bad = 0, set_bad = 0;
    double worst_rest = 0, worst_lse = 0;
};

// Score row r (ids, lps, rest, next_lp) against the decode logits z of the same position.
void check_row(const engine::ScoreRows& s, size_t r, const float* z, int next, RowCheck& c) {
    ++c.rows;
    const int32_t* id = s.top_id.data() + r * K;
    const float* lp = s.top_lp.data() + r * K;
    // the set and order: value desc, id asc; nothing outside is larger than the 256th, ties to the lower id
    bool order = true;
    for (int k = 1; k < K; ++k) {
        const float a = z[id[k - 1]], b = z[id[k]];
        order = order && (a > b || (a == b && id[k - 1] < id[k]));
    }
    const float T = z[id[K - 1]];
    std::vector<char> in(V, 0);
    for (int k = 0; k < K; ++k) in[static_cast<size_t>(id[k])] = 1;
    bool set = true;
    for (int i = 0; i < V && set; ++i)
        if (!in[static_cast<size_t>(i)] && (z[i] > T || (z[i] == T && i < id[K - 1]))) set = false;
    c.ids_bad += !order;
    c.set_bad += !set;
    // one L for all 256: try the L recovered from the first entry and its neighbours
    const float L0 = z[id[0]] - lp[0];
    float L = L0;
    bool lp_ok = false;
    for (int d = -4; d <= 4 && !lp_ok; ++d) {
        float cand = L0;
        for (int j = 0; j < std::abs(d); ++j) cand = std::nextafter(cand, d > 0 ? INFINITY : -INFINITY);
        bool all = true;
        for (int k = 0; k < K && all; ++k) all = std::bit_cast<uint32_t>(z[id[k]] - cand) == std::bit_cast<uint32_t>(lp[k]);
        if (all) lp_ok = true, L = cand;
    }
    c.lp_bad += !lp_ok;
    if (next >= 0) c.next_bad += std::bit_cast<uint32_t>(z[next] - L) != std::bit_cast<uint32_t>(s.next_lp[r]);
    else c.next_bad += !std::isnan(s.next_lp[r]);
    double m = -INFINITY;
    for (int i = 0; i < V; ++i) m = std::max(m, static_cast<double>(z[i]));
    double sum = 0, rest = 0;
    for (int i = 0; i < V; ++i) {
        const double e = std::exp(static_cast<double>(z[i]) - m);
        sum += e;
        if (!in[static_cast<size_t>(i)]) rest += std::exp(static_cast<double>(z[i]) - L);
    }
    c.worst_lse = std::max(c.worst_lse, std::fabs(m + std::log(sum) - L));
    const double dr = std::fabs(rest - s.rest[r]) / std::max(rest, 1e-30);
    c.worst_rest = std::max(c.worst_rest, rest > 1e-30 ? dr : std::fabs(rest - s.rest[r]));
    c.rest_bad += rest > 1e-20 && dr > 1e-4;
}

bool same_rows(const engine::ScoreRows& a, const engine::ScoreRows& b) {
    return a.top_id == b.top_id && std::memcmp(a.top_lp.data(), b.top_lp.data(), a.top_lp.size() * 4) == 0 &&
           std::memcmp(a.rest.data(), b.rest.data(), a.rest.size() * 4) == 0 &&
           std::memcmp(a.next_lp.data(), b.next_lp.data(), a.next_lp.size() * 4) == 0;
}

int run_identity(int stage) {
    const std::vector<std::string> names = {"agent/02_off_call_logprobs", "copy/03_code_python", "chat/03_code_python",
                                            "score/02_prose_german", "chat/13_document_6000"};
    std::vector<Doc> docs(names.size());
    size_t longest = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        if (!load_doc(names[i], docs[i])) return 1;
        longest = std::max(longest, docs[i].tokens.size());
    }
    auto core = open(true, false, stage, static_cast<int>(longest) + 64);
    if (!core) return 1;
    std::printf("gate_probe identity: %s, score mode against decode windows of 32 rows\n", engine::stage_name(core->stage2()).c_str());
    std::string err;
    int failed = 0;
    std::vector<engine::ScoreRows> first(docs.size());
    std::vector<float> z(static_cast<size_t>(V) * engine::kMaxWindow);
    for (size_t di = 0; di < docs.size(); ++di) {
        const Doc& d = docs[di];
        const auto t0 = Clock::now();
        if (!core->reset(0, &err) || !core->score(0, d.tokens, {}, &first[di], &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        const double ts = secs(t0);
        if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        RowCheck c;
        const size_t n = d.tokens.size();
        for (size_t i = 0; i < n; i += engine::kMaxWindow) {
            const size_t w = std::min<size_t>(engine::kMaxWindow, n - i);
            const engine::WindowIn wi{0, std::span<const int32_t>(d.tokens.data() + i, w)};
            engine::WindowOut wo[1];
            if (!core->window(std::span(&wi, 1), engine::Mode::score, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            for (size_t j = 0; j < w; ++j) {
                float* zr = z.data() + j * V;
                if (!core->read_logits_row(static_cast<int>(j), zr, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                const size_t p = i + j;
                check_row(first[di], p, zr, p + 1 < n ? d.tokens[p + 1] : -1, c);
            }
        }
        const bool ok = c.ids_bad == 0 && c.set_bad == 0 && c.lp_bad == 0 && c.next_bad == 0 && c.rest_bad == 0;
        failed += !ok;
        std::printf("  %-28s %5ld positions (score %.2f s): order %ld, set %ld, log-probs %ld, next %ld, rest %ld rows "
                    "differ; |L - lse(f64)| <= %.1e, rest rel. <= %.1e: %s\n",
                    d.name.c_str(), c.rows, ts, c.ids_bad, c.set_bad, c.lp_bad, c.next_bad, c.rest_bad, c.worst_lse,
                    c.worst_rest, ok ? "ok" : "FAIL");
    }
    {   // single steps (the decode graph of one row) for the first 64 positions of the first document
        const Doc& d = docs[0];
        RowCheck c;
        if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        for (size_t p = 0; p < 64; ++p) {
            if (!core->step(0, d.tokens[p], true, nullptr, &err) || !core->read_logits(z.data(), &err))
                return std::printf("ERROR: %s\n", err.c_str()), 1;
            check_row(first[0], p, z.data(), d.tokens[p + 1], c);
        }
        const bool ok = c.ids_bad == 0 && c.set_bad == 0 && c.lp_bad == 0 && c.next_bad == 0 && c.rest_bad == 0;
        failed += !ok;
        std::printf("  %-28s %5ld positions by single steps: %ld/%ld/%ld/%ld/%ld rows differ: %s\n", d.name.c_str(),
                    c.rows, c.ids_bad, c.set_bad, c.lp_bad, c.next_bad, c.rest_bad, ok ? "ok" : "FAIL");
    }
    // fresh state per document: score every document again in reverse order, after the others, with its own routed
    // experts forced (forced routing must give the free run's bits when the experts are the run's own)
    for (size_t di = docs.size(); di-- > 0;) {
        engine::ScoreRows again;
        if (!core->reset(0, &err) || !core->score(0, docs[di].tokens, {}, first[di].experts, &again, &err))
            return std::printf("ERROR: %s\n", err.c_str()), 1;
        const bool ok = same_rows(first[di], again) && again.experts == first[di].experts;
        failed += !ok;
        std::printf("  %-28s scored again after other documents, own experts forced: %s\n", docs[di].name.c_str(),
                    ok ? "bit-identical" : "DIFFERS (FAIL)");
    }
    std::printf("RESULT %s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ trace

template <class T>
void put(std::string& o, const T* p, size_t n) {
    o.append(reinterpret_cast<const char*>(p), n * sizeof(T));
}
void put_u32(std::string& o, uint32_t v) { put(o, &v, 1); }

struct Trace {   // one document of a trace: per position
    std::vector<int32_t> top_id, experts;
    std::vector<float> top_lp, rest, next_lp, g_lp, g_rest, streams;
};

// A trace directory written before: its documents' top ids (for the gather) and experts (for --force).
bool read_trace(const std::filesystem::path& dir, const std::vector<Doc>& docs, std::vector<Trace>& tr) {
    std::string a, b;
    if (!read_all(dir / "trace.bin", a) || !read_all(dir / "trace.side", b) || a.compare(0, 8, "NBGATE01") != 0) {
        std::printf("ERROR: no trace in %s\n", dir.string().c_str());
        return false;
    }
    size_t pos = 8;
    auto u32 = [&](const std::string& s, size_t& p) {
        uint32_t v = 0;
        std::memcpy(&v, s.data() + p, 4);
        p += 4;
        return v;
    };
    const uint32_t k = u32(a, pos), nd = u32(a, pos), flags = u32(a, pos), meta = u32(a, pos);
    if (k != static_cast<uint32_t>(K) || nd != docs.size()) return std::printf("ERROR: the trace in %s holds other documents\n", dir.string().c_str()), false;
    pos += meta;
    tr.assign(nd, {});
    for (size_t i = 0; i < nd; ++i) {
        const uint32_t nl = u32(a, pos);
        const std::string name = a.substr(pos, nl);
        pos += nl;
        const uint32_t n = u32(a, pos);
        if (name != docs[i].name || n != docs[i].tokens.size() || std::memcmp(a.data() + pos, docs[i].tokens.data(), n * 4) != 0)
            return std::printf("ERROR: the trace in %s holds other documents (%s)\n", dir.string().c_str(), name.c_str()), false;
        pos += n * 4;
    }
    for (size_t i = 0; i < nd; ++i) {
        const size_t n = docs[i].tokens.size();
        tr[i].top_id.resize(n * K);
        std::memcpy(tr[i].top_id.data(), a.data() + pos, n * K * 4);
        pos += n * K * 4 + n * K * 4 + n * 8 + (flags & 1 ? n * K * 4 + n * 4 : 0);
    }
    size_t q = 4;
    for (size_t i = 0; i < nd; ++i) {
        const size_t n = u32(b, q);
        tr[i].experts.resize(n * engine::kLayers * 8);
        std::memcpy(tr[i].experts.data(), b.data() + q, tr[i].experts.size() * 4);
        q += tr[i].experts.size() * 4 + n * kTaps * kW * 4;
    }
    return true;
}

int run_trace(const std::vector<std::string>& args) {
    if (args.empty()) return std::printf("usage: gate_probe trace <out dir> [--stage s] [--null] [--ref dir] [--force dir] [--docs a,b] [--max n]\n"), 2;
    const std::filesystem::path out = args[0];
    int stage = 0;
    bool null_cand = false;
    std::string ref_dir, force_dir, null_sel = "1", fakeq;
    // the trace set: 2,034 positions, about 50 s (chat answers in four languages and code, a long answer, an agent call)
    std::vector<std::string> names = {"chat/02_prose_facts", "chat/03_code_python", "chat/04_code_cpp", "chat/05_json",
                                      "chat/06_numbered_list", "chat/07_german", "chat/09_chinese",
                                      "score/03_code_python", "agent/02_off_call_logprobs"};
    size_t max_tokens = 0;
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--null") {   // --null [n]: null candidate n (engine NIBBLER_GATE_NULL, gate_run --null)
            null_cand = true;
            if (i + 1 < args.size() && !args[i + 1].empty() && args[i + 1][0] >= '0' && args[i + 1][0] <= '9') null_sel = args[++i];
            continue;
        }
        if (i + 1 >= args.size()) return std::printf("option %s needs a value\n", a.c_str()), 2;
        const std::string& v = args[++i];
        if (a == "--stage") stage = parse_stage(v);
        else if (a == "--ref") ref_dir = v;
        else if (a == "--force") force_dir = v;
        else if (a == "--fakeq") fakeq = v;
        else if (a == "--docs") names = split(v);
        else if (a == "--max") max_tokens = static_cast<size_t>(std::stoul(v));
        else return std::printf("unknown option %s\n", a.c_str()), 2;
    }
    std::vector<Doc> docs(names.size());
    size_t longest = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        if (!load_doc(names[i], docs[i], max_tokens)) return 1;
        longest = std::max(longest, docs[i].tokens.size());
    }
    std::vector<Trace> ref, force;
    if (!ref_dir.empty() && !read_trace(ref_dir, docs, ref)) return 1;
    if (!force_dir.empty() && !read_trace(force_dir, docs, force)) return 1;
#ifdef _MSC_VER
    if (null_cand) _putenv_s("NIBBLER_GATE_NULL", null_sel.c_str()), stage = 0;
    if (!fakeq.empty()) _putenv_s("NIBBLER_GATE_FAKEQ", fakeq.c_str()), stage = 0;
#else
    if (null_cand) setenv("NIBBLER_GATE_NULL", null_sel.c_str(), 1), stage = 0;
    if (!fakeq.empty()) setenv("NIBBLER_GATE_FAKEQ", fakeq.c_str(), 1), stage = 0;
#endif
    auto core = open(false, true, stage, static_cast<int>(longest) + 64);
    if (!core) return 1;
    const std::string form = engine::stage_name(core->stage2()) + (null_cand ? " + one ulp (null candidate " + null_sel + ")" : "") +
                             (fakeq.empty() ? "" : " + int8 values of " + fakeq + " (emulated)") +
                             (force_dir.empty() ? "" : ", forced routing");
    std::printf("gate_probe trace: %s (decode path, debug pass)\n", form.c_str());
    std::string err;
    std::vector<Trace> tr(docs.size());
    std::vector<float> z(V);
    std::vector<int32_t> order(V);
    size_t positions = 0;
    const auto t0 = Clock::now();
    for (size_t di = 0; di < docs.size(); ++di) {
        const Doc& d = docs[di];
        Trace& t = tr[di];
        const size_t n = d.tokens.size();
        positions += n;
        t.top_id.resize(n * K), t.top_lp.resize(n * K), t.rest.resize(n), t.next_lp.resize(n);
        t.experts.resize(n * engine::kLayers * 8), t.streams.resize(n * kTaps * kW);
        if (!ref.empty()) t.g_lp.resize(n * K), t.g_rest.resize(n);
        if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        for (size_t p = 0; p < n; ++p) {
            engine::DebugResult dbg;
            const int* f = force.empty() ? nullptr : force[di].experts.data() + p * engine::kLayers * 8;
            if (!core->step_debug(0, d.tokens[p], f, nullptr, &dbg, &err) || !core->read_logits(z.data(), &err))
                return std::printf("ERROR: %s\n", err.c_str()), 1;
            std::memcpy(t.experts.data() + p * engine::kLayers * 8, dbg.experts.data(), engine::kLayers * 8 * 4);
            for (int k = 0; k < kTaps; ++k)
                std::memcpy(t.streams.data() + (p * kTaps + k) * kW, dbg.streams.data() + static_cast<size_t>(kTapLayers[k]) * kW, kW * 4);
            // log-softmax in f64, top-256 (value desc, id asc), the mass of the others
            double m = -INFINITY;
            for (int i = 0; i < V; ++i) m = std::max(m, static_cast<double>(z[i]));
            double s = 0;
            for (int i = 0; i < V; ++i) s += std::exp(static_cast<double>(z[i]) - m);
            const double lse = m + std::log(s);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + K, order.end(),
                              [&](int a, int b) { return z[a] > z[b] || (z[a] == z[b] && a < b); });
            std::vector<char> in(V, 0);
            double top = 0;
            for (int k = 0; k < K; ++k) {
                const int id = order[static_cast<size_t>(k)];
                t.top_id[p * K + k] = id, t.top_lp[p * K + k] = static_cast<float>(z[id] - lse);
                in[static_cast<size_t>(id)] = 1;
                top += std::exp(static_cast<double>(z[id]) - lse);
            }
            double rest = 0;
            for (int i = 0; i < V; ++i)
                if (!in[static_cast<size_t>(i)]) rest += std::exp(static_cast<double>(z[i]) - lse);
            t.rest[p] = static_cast<float>(rest);
            t.next_lp[p] = p + 1 < n ? static_cast<float>(z[d.tokens[p + 1]] - lse) : NAN;
            if (!ref.empty()) {
                std::vector<char> g(V, 0);
                for (int k = 0; k < K; ++k) {
                    const int id = ref[di].top_id[p * K + k];
                    g[static_cast<size_t>(id)] = 1;
                    t.g_lp[p * K + k] = static_cast<float>(z[id] - lse);
                }
                double gr = 0;
                for (int i = 0; i < V; ++i)
                    if (!g[static_cast<size_t>(i)]) gr += std::exp(static_cast<double>(z[i]) - lse);
                t.g_rest[p] = static_cast<float>(gr);
            }
        }
    }
    const double ts = secs(t0);
    std::error_code ec;
    std::filesystem::create_directories(out, ec);
    std::string meta = std::format("{{\"form\": \"{}\", \"set\": \"trace\", \"positions\": {}, \"seconds\": {:.2f}}}", form, positions, ts);
    std::string a = "NBGATE01", b;
    put_u32(a, K), put_u32(a, static_cast<uint32_t>(docs.size())), put_u32(a, ref.empty() ? 0u : 1u), put_u32(a, static_cast<uint32_t>(meta.size()));
    a += meta;
    for (const Doc& d : docs) {
        put_u32(a, static_cast<uint32_t>(d.name.size()));
        a += d.name;
        put_u32(a, static_cast<uint32_t>(d.tokens.size()));
        put(a, d.tokens.data(), d.tokens.size());
    }
    put_u32(b, static_cast<uint32_t>(docs.size()));
    for (size_t di = 0; di < docs.size(); ++di) {
        const Trace& t = tr[di];
        put(a, t.top_id.data(), t.top_id.size()), put(a, t.top_lp.data(), t.top_lp.size());
        put(a, t.rest.data(), t.rest.size()), put(a, t.next_lp.data(), t.next_lp.size());
        if (!ref.empty()) put(a, t.g_lp.data(), t.g_lp.size()), put(a, t.g_rest.data(), t.g_rest.size());
        put_u32(b, static_cast<uint32_t>(docs[di].tokens.size()));
        put(b, t.experts.data(), t.experts.size());
        put(b, t.streams.data(), t.streams.size());
    }
    std::ofstream fa(out / "trace.bin", std::ios::binary), fb(out / "trace.side", std::ios::binary);
    fa.write(a.data(), static_cast<std::streamsize>(a.size()));
    fb.write(b.data(), static_cast<std::streamsize>(b.size()));
    if (!fa || !fb) return std::printf("ERROR: cannot write %s\n", out.string().c_str()), 1;
    std::printf("%zu documents, %zu positions in %.1f s -> %s\nRESULT PASS\n", docs.size(), positions, ts, out.string().c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    std::vector<std::string> rest(argv + std::min(argc, 2), argv + argc);
    if (mode == "identity") {
        int stage = 0;
        for (size_t i = 0; i + 1 < rest.size(); ++i)
            if (rest[i] == "--stage") stage = parse_stage(rest[i + 1]);
        return run_identity(stage);
    }
    if (mode == "trace") return run_trace(rest);
    std::printf("usage: gate_probe identity [--stage s] | trace <out dir> [--stage s] [--null] [--ref dir] [--force dir] [--docs a,b] [--max n]\n");
    return 2;
}
