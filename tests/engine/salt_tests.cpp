// salt_tests.cpp - RequestSpec::cache_salt on the real engine (2026-12-17): through fp4::Engine, identical prompts with
// different salts get no cached tokens (Finish::cached_tokens 0), identical salts and unsalted repeats do, and an
// unsalted request never takes a salted conversation's cells. Greedy replies are the same tokens either way (a cached
// read holds the bits of a fresh one, F4). RequestSpec::cache_prompt false (2026-12-20): a cached prompt is read cold,
// and nothing of the request is kept (the next ordinary request with its prompt finds nothing), while the cached
// conversation it ran beside is untouched. Loads the model: run through tools\gpu.ps1 (NIBBLER_MODELS set).
#include <condition_variable>
#include <cstdio>
#include <format>
#include <mutex>
#include <span>
#include <string>
#include <vector>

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
    std::vector<int32_t> out() {
        std::lock_guard l(mu_);
        return out_;
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<int32_t> out_;
    fp4::Finish fin_;
    bool over_ = false;
};

struct Got {
    int cached = -1, prompt = 0;
    bool ok = false;
    std::vector<int32_t> ids;
};

Got run(fp4::Engine& e, const std::vector<int32_t>& prompt, std::string_view salt, bool cache = true) {
    fp4::RequestSpec spec;
    spec.ids = prompt;
    spec.sampling.temperature = 0;
    spec.max_tokens = 24;
    spec.cache_salt = salt;
    spec.cache_prompt = cache;
    Wait w;
    Got g;
    auto id = e.submit(spec, &w);
    if (!id) return g;
    const fp4::Finish f = w.wait();
    g.ok = f.reason == fp4::FinishReason::stop || f.reason == fp4::FinishReason::length;
    g.cached = f.cached_tokens;
    g.prompt = f.prompt_tokens;
    g.ids = w.out();
    return g;
}

}  // namespace

int main() {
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
    auto e = fp4::Engine::open(s);
    if (!e) {
        std::printf("engine: %s\n", e.error().message.c_str());
        return 1;
    }
    // a system turn of more than 256 tokens (the cache's root point) and a short question
    std::string sys = "You are a careful assistant. ";
    for (int i = 0; i < 40; ++i) sys += "Rule " + std::to_string(i) + ": answer briefly and exactly. ";
    std::vector<int32_t> prompt;
    tok.encode_with_special("<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\nName three prime numbers."
                            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                            prompt);
    std::printf("salt_tests: prompt %zu tokens\n", prompt.size());
    fp4::Engine& en = **e;
    const Got a0 = run(en, prompt, {});
    const Got a1 = run(en, prompt, {});
    expect(a0.ok && a0.cached == 0, std::format("unsalted, first: cached {} (0 expected)", a0.cached));
    expect(a1.ok && a1.cached > 256, std::format("unsalted repeat: cached {} of {}", a1.cached, a1.prompt));
    const Got s1 = run(en, prompt, "alpha");
    expect(s1.ok && s1.cached == 0, std::format("salt alpha, first: cached {} (0: the unsalted cells are not shared)", s1.cached));
    const Got s1b = run(en, prompt, "alpha");
    expect(s1b.ok && s1b.cached == a1.cached, std::format("salt alpha again: cached {} (as the unsalted repeat, {})", s1b.cached, a1.cached));
    const Got s2 = run(en, prompt, "beta");
    expect(s2.ok && s2.cached == 0, std::format("salt beta: cached {} (0)", s2.cached));
    const Got a2 = run(en, prompt, {});
    expect(a2.ok && a2.cached == a1.cached, std::format("unsalted after the salted ones: cached {} ({})", a2.cached, a1.cached));
    // a salted conversation continued by an unsalted request: no sharing that way either
    std::vector<int32_t> longer = prompt;
    tok.encode_with_special("Three primes.<|im_end|>\n<|im_start|>user\nAnd two more?<|im_end|>\n<|im_start|>assistant\n"
                            "<think>\n\n</think>\n\n",
                            longer);
    const Got g1 = run(en, longer, "gamma");
    expect(g1.ok && g1.cached == 0, std::format("salt gamma, a new prompt: cached {} (0)", g1.cached));
    const Got g2 = run(en, longer, "gamma2");
    expect(g2.ok && g2.cached == 0, std::format("salt gamma2, the same prompt: cached {} (0)", g2.cached));
    // cache_prompt false: the cached prompt read cold, the cached conversation still there afterwards
    const Got n1 = run(en, prompt, {}, false);
    expect(n1.ok && n1.cached == 0, std::format("cache_prompt false, a cached prompt: cached {} (0)", n1.cached));
    const Got a3 = run(en, prompt, {});
    expect(a3.ok && a3.cached == a1.cached, std::format("unsalted after it: cached {} ({}: untouched)", a3.cached, a1.cached));
    // a new prompt (another system turn) sent twice with cache_prompt false: both cold, and nothing of them is kept
    std::vector<int32_t> fresh;
    tok.encode_with_special("<|im_start|>system\nAnother rule set. " + sys + "<|im_end|>\n<|im_start|>user\nName three "
                            "prime numbers.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                            fresh);
    const Got f1 = run(en, fresh, {}, false);
    const Got f2 = run(en, fresh, {}, false);
    expect(f1.ok && f1.cached == 0 && f2.ok && f2.cached == 0,
           std::format("cache_prompt false twice, a new prompt: cached {}, {} (0, 0)", f1.cached, f2.cached));
    const Got f3 = run(en, fresh, {});
    expect(f3.ok && f3.cached == 0, std::format("an ordinary request after them: cached {} (0: nothing was kept)", f3.cached));
    const Got f4 = run(en, fresh, {});
    expect(f4.ok && f4.cached > 256, std::format("its repeat: cached {} of {}", f4.cached, f4.prompt));
    expect(f1.ids == f2.ids && f1.ids == f3.ids && f1.ids == f4.ids && !f1.ids.empty(),
           std::format("greedy: the same {} tokens with and without cache_prompt", f1.ids.size()));
    // greedy replies: the same tokens cold (salted) and cached (unsalted)
    expect(a0.ids == a1.ids && a0.ids == s1.ids && a0.ids == s1b.ids && a0.ids == s2.ids && a0.ids == n1.ids && !a0.ids.empty(),
           std::format("greedy: the same {} tokens cold and cached", a0.ids.size()));
    std::printf("salt_tests: %lld checks, %lld failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
