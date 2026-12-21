// predict_tests.cpp - RequestSpec::prediction (OpenAI's predicted outputs, src/engine/README.md "Prediction field").
// lookup: PromptLookup's side text on the host (no model): where its places sit among the prompt's and the written
// tokens', that a match never crosses its ends, that tokens() stays prompt + written. engine (loads the model; run
// through tools\gpu.ps1): an edit whose prompt shows the file with line numbers, through fp4::Engine with and without the
// prediction: the same tokens greedy and sampled with a fixed seed (NIBBLER_SPEC=match, the seed-exact acceptance),
// kept drafts from the prediction counted (Finish::prediction_accepted), and the conversation cache keeps the request's
// real tokens (a follow-up resumes as far as without the prediction).
// usage: engine_predict_tests [lookup] [engine] [wide] (none: lookup and engine; wide: the engine part with 128-row rounds)
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "src/engine/lookup.h"
#include "src/model/devdirs.h"
#include "src/server/engine_api.h"
#include "src/text/tokenizer.h"

namespace {

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fails;
    return ok;
}

using V = std::vector<int32_t>;
using fp4::engine::PromptLookup;

std::string show(std::span<const int32_t> v) {
    std::string s;
    for (int32_t t : v) s += std::format("{} ", t);
    return s;
}

void test_lookup() {
    std::printf("lookup: the side text\n");
    {   // no side: as before
        PromptLookup l;
        l.push(V{1, 2, 3, 9, 1, 2, 3});
        const PromptLookup::Match m = l.find();
        expect(m.length == 3 && !m.side && m.start == 3 && m.avail == 4, std::format("no side: length {} start {} avail {}", m.length, m.start, m.avail));
    }
    {   // equal length in the prompt and the side: the side is newer, it wins; tokens() without it
        PromptLookup l;
        l.push(V{5, 1, 2, 7, 8, 9});
        l.set_side(V{1, 2, 3, 4});
        l.push(V{1, 2});
        const PromptLookup::Match m = l.find();
        const auto p = l.proposal(m);
        expect(m.side && m.length == 2 && p.size() == 2 && p[0] == 3 && p[1] == 4,
               std::format("a tie goes to the side: side {} length {} proposes {}", m.side, m.length, show(p)));
        expect(l.tokens().size() == 8 && l.tokens()[6] == 1, std::format("tokens() is prompt + written ({} tokens)", l.tokens().size()));
    }
    {   // a longer match in the prompt beats the side
        PromptLookup l;
        l.push(V{4, 1, 2, 7, 4});
        l.set_side(V{1, 2, 3});
        l.push(V{1, 2});   // suffix 4 1 2: in the prompt with length 3, in the side with length 2
        const PromptLookup::Match m = l.find();
        expect(!m.side && m.length == 3 && l.proposal(m)[0] == 7, std::format("the longer prompt match wins: side {} length {}", m.side, m.length));
    }
    {   // a match does not run across the side's start, and the side's last token proposes nothing
        PromptLookup l;
        l.push(V{6, 9});
        l.set_side(V{9, 6, 9});   // the prompt ends 6 9 and the side starts 9: no match of length 3 across it
        l.push(V{6, 9});          // suffix 9 6 9: side place 2 matches 3 but is its last; the prompt's 6 9 wins
        const PromptLookup::Match m = l.find();
        expect(!m.side && m.length == 2, std::format("the side's last token proposes nothing: side {} length {} avail {}", m.side, m.length, m.avail));
        PromptLookup l2;
        l2.push(V{3, 8});
        l2.set_side(V{8, 5});
        l2.push(V{3, 8});
        const PromptLookup::Match m2 = l2.find();   // 3 8 is in the prompt (length 2); in the side only "8" (length 1)
        expect(!m2.side && m2.length == 2, std::format("no match across the side's start: side {} length {}", m2.side, m2.length));
    }
    {   // written tokens are newer than the side: a tie goes to them
        PromptLookup l;
        l.push(V{0});
        l.set_side(V{1, 2, 3});
        l.push(V{1, 2, 4, 1, 2});
        const PromptLookup::Match m = l.find();
        expect(!m.side && m.length == 2 && l.proposal(m)[0] == 4, std::format("written beat the side on a tie: side {} proposes {}", m.side, show(l.proposal(m))));
    }
    {   // clear() drops the side
        PromptLookup l;
        l.push(V{1});
        l.set_side(V{1, 2});
        l.clear();
        l.push(V{1, 1});
        const PromptLookup::Match m = l.find();
        expect(!m.side && m.length == 1, std::format("clear drops the side: side {} length {}", m.side, m.length));
    }
}

class Wait final : public fp4::Sink {
public:
    void tokens(std::span<const int32_t> ids, std::span<const fp4::TokenInfo>) override {
        std::lock_guard l(mu_);
        out_.insert(out_.end(), ids.begin(), ids.end());
    }
    void done(fp4::Finish f) override {
        std::lock_guard l(mu_);
        fin_ = f;
        over_ = true;
        cv_.notify_all();
    }
    fp4::Finish wait() {
        std::unique_lock l(mu_);
        cv_.wait(l, [&] { return over_; });
        return fin_;
    }
    V out() {
        std::lock_guard l(mu_);
        return out_;
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    V out_;
    fp4::Finish fin_;
    bool over_ = false;
};

struct Got {
    bool ok = false;
    fp4::Finish fin;
    V ids;
    double tok_s() const { return fin.predicted_ms > 0 ? fin.decoded_n * 1000.0 / fin.predicted_ms : 0.0; }
};

Got run(fp4::Engine& e, const V& prompt, const V& prediction, float temperature, std::string_view salt, int max_tokens) {
    fp4::RequestSpec spec;
    spec.ids = prompt;
    spec.prediction = prediction;
    spec.sampling.temperature = temperature;
    spec.sampling.top_p = 0.95f;
    spec.sampling.top_k = 20;
    spec.sampling.seed = 42;
    spec.max_tokens = max_tokens;
    spec.cache_salt = salt;
    Wait w;
    Got g;
    if (!e.submit(spec, &w)) return g;
    g.fin = w.wait();
    g.ok = g.fin.reason == fp4::FinishReason::stop || g.fin.reason == fp4::FinishReason::length;
    g.ids = w.out();
    return g;
}

// A small C++ file: the edit renames `scale` to `scale_by`.
std::string source_file(bool renamed) {
    const char* name = renamed ? "scale_by" : "scale";
    std::string s = "// geometry.h - small vector helpers\n#pragma once\n\n#include <cmath>\n\nstruct Vec3 {\n    float x = 0, y = 0, z = 0;\n};\n\n";
    s += std::format("inline Vec3 {}(Vec3 v, float k) {{ return {{v.x * k, v.y * k, v.z * k}}; }}\n\n", name);
    const char* ops[] = {"add", "sub", "mul", "min", "max"};
    const char* exprs[] = {"a.x + b.x, a.y + b.y, a.z + b.z", "a.x - b.x, a.y - b.y, a.z - b.z", "a.x * b.x, a.y * b.y, a.z * b.z",
                           "std::fmin(a.x, b.x), std::fmin(a.y, b.y), std::fmin(a.z, b.z)",
                           "std::fmax(a.x, b.x), std::fmax(a.y, b.y), std::fmax(a.z, b.z)"};
    for (int i = 0; i < 5; ++i) s += std::format("inline Vec3 {}(Vec3 a, Vec3 b) {{\n    return {{{}}};\n}}\n\n", ops[i], exprs[i]);
    s += "inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }\n\n";
    s += "inline float length(Vec3 v) { return std::sqrt(dot(v, v)); }\n\n";
    s += std::format("inline Vec3 normalize(Vec3 v) {{\n    const float n = length(v);\n    return n > 0 ? {}(v, 1.0f / n) : v;\n}}\n\n", name);
    s += std::format("inline Vec3 lerp(Vec3 a, Vec3 b, float t) {{ return add({}(a, 1.0f - t), {}(b, t)); }}\n\n", name, name);
    s += "inline Vec3 cross(Vec3 a, Vec3 b) {\n    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};\n}\n\n";
    s += std::format("inline Vec3 reflect(Vec3 v, Vec3 n) {{ return sub(v, {}(n, 2.0f * dot(v, n))); }}\n", name);
    return s;
}

std::string numbered(const std::string& s) {   // as agents' read tools show a file (cat -n)
    std::string out;
    int line = 1;
    size_t at = 0;
    while (at < s.size()) {
        size_t nl = s.find('\n', at);
        if (nl == std::string::npos) nl = s.size();
        out += std::format("{:6}\t{}\n", line++, s.substr(at, nl - at));
        at = nl + 1;
    }
    return out;
}

void set_spec(const char* v) {
#ifdef _WIN32
    _putenv_s("NIBBLER_SPEC", v ? v : "");
#else
    if (v) setenv("NIBBLER_SPEC", v, 1);
    else unsetenv("NIBBLER_SPEC");
#endif
}

int test_engine(int wide) {
    fp4::text::Tokenizer tok;
    std::string err;
    const std::string model = fp4::model::dev_model_dir();
    if (!tok.load(model, &err)) {
        std::printf("tokenizer: %s\n", err.c_str());
        return 1;
    }
    fp4::Settings s;
    s.model_dir = model;
    s.drafter_dir = fp4::model::dev_drafter_dir();
    s.w4_file = fp4::model::dev_w4_file();
    s.max_context = 16384;
    s.slots = 2;
    s.kv_gib = 1;
    s.copy_wide = wide;
    auto e = fp4::Engine::open(s);
    if (!e) {
        std::printf("engine: %s\n", e.error().message.c_str());
        return 1;
    }
    fp4::Engine& en = **e;
    const std::string file = source_file(false), want = source_file(true);
    V prompt, prediction;
    tok.encode_with_special("<|im_start|>user\nThis is include/geometry.h as the read tool shows it:\n" + numbered(file) +
                                "\nRename the function `scale` to `scale_by` everywhere. Reply with the whole new file in "
                                "one ```cpp block, without line numbers, and nothing else.<|im_end|>\n<|im_start|>assistant\n"
                                "<think>\n\n</think>\n\n",
                            prompt);
    tok.encode("```cpp\n" + want + "```", prediction);
    std::printf("engine (copy_wide %d): prompt %zu tokens, prediction %zu tokens\n", wide, prompt.size(), prediction.size());
    const int max_tokens = static_cast<int>(prediction.size()) + 64;
    // greedy: the same tokens with and without; drafts from the prediction counted only with it
    set_spec(nullptr);
    const Got g0 = run(en, prompt, {}, 0.0f, "g0", max_tokens);
    const Got g1 = run(en, prompt, prediction, 0.0f, "g1", max_tokens);
    expect(g0.ok && g1.ok && g0.ids == g1.ids && !g0.ids.empty(),
           std::format("greedy: the same {} tokens with and without the prediction ({} with it)", g0.ids.size(), g1.ids.size()));
    expect(g0.fin.prediction_accepted == 0 && g1.fin.prediction_accepted > 0 && g1.fin.prediction_accepted <= g1.fin.draft_accepted,
           std::format("greedy: drafts from the prediction kept: {} without, {} with (of {} kept drafts)", g0.fin.prediction_accepted,
                       g1.fin.prediction_accepted, g1.fin.draft_accepted));
    std::printf("  greedy: %.1f tok/s without, %.1f with; kept drafts %d of %d / %d of %d\n", g0.tok_s(), g1.tok_s(),
                g0.fin.draft_accepted, g0.fin.draft_n, g1.fin.draft_accepted, g1.fin.draft_n);
    // sampled with a fixed seed, sample-and-match acceptance (seed-exact): the same tokens
    set_spec("match");
    const Got s0 = run(en, prompt, {}, 0.7f, "s0", max_tokens);
    const Got s1 = run(en, prompt, prediction, 0.7f, "s1", max_tokens);
    set_spec(nullptr);
    expect(s0.ok && s1.ok && s0.ids == s1.ids && !s0.ids.empty(),
           std::format("sampled (T 0.7, seed 42, NIBBLER_SPEC=match): the same {} tokens with and without ({} with it)",
                       s0.ids.size(), s1.ids.size()));
    std::printf("  sampled: %.1f tok/s without, %.1f with; drafts from the prediction kept %d\n", s0.tok_s(), s1.tok_s(),
                s1.fin.prediction_accepted);
    // the conversation cache keeps prompt + written, not the prediction: a follow-up resumes as far either way
    auto follow = [&](const Got& g) {
        V next = prompt;
        next.insert(next.end(), g.ids.begin(), g.ids.end());
        if (!next.empty() && next.back() != 248046) next.push_back(248046);   // <|im_end|> if the reply was cut
        V tail;
        tok.encode_with_special("\n<|im_start|>user\nThanks. Now say OK.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", tail);
        next.insert(next.end(), tail.begin(), tail.end());
        return next;
    };
    const Got f0 = run(en, follow(g0), {}, 0.0f, "g0", 8);
    const Got f1 = run(en, follow(g1), {}, 0.0f, "g1", 8);
    expect(f0.ok && f1.ok && f0.fin.cached_tokens == f1.fin.cached_tokens && f1.fin.cached_tokens > static_cast<int>(prompt.size()),
           std::format("a follow-up resumes at {} tokens after the prediction request, {} after the one without (prompt {})",
                       f1.fin.cached_tokens, f0.fin.cached_tokens, prompt.size()));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool lookup = false, engine = false;
    int wide = -1;
    for (int a = 1; a < argc; ++a) {
        if (std::strcmp(argv[a], "lookup") == 0) lookup = true;
        else if (std::strcmp(argv[a], "engine") == 0) engine = true;
        else if (std::strcmp(argv[a], "wide") == 0) engine = true, wide = 128;
        else {
            std::printf("usage: engine_predict_tests [lookup] [engine] [wide]\n");
            return 1;
        }
    }
    if (!lookup && !engine) lookup = engine = true;
    if (lookup) test_lookup();
    if (engine && test_engine(wide) != 0) return 1;
    std::printf("engine_predict_tests: %lld checks, %lld failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
