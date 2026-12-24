// copy_test.cpp - nano_copy_test: copy drafts (engine.h option copy) on the whole model with a rewrite request: a
// source file of about 300 lines and "return it with X renamed to Y", greedy and sampled (T 1, min_p 0.005, seed 42:
// the server's defaults when the app sends no temperature). One engine per process (a second engine with MTP in one
// process gets head drafts that are never kept: tokens right, speed wrong): run it without copy and --save the
// tokens, then with copy and --ref them: the tokens must be the same. Prints the speed and the drafts kept. Exit 0/1.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 240 build\copy\bin\nano_copy_test.exe [--models dir] [--copy 16] [--n 800]
//      [--file src/nano/head_screen.cu] [--from seeds --to probes] [--plain] [--mtp 1] [--sampled 1] [--greedy 1]
//      [--save FILE] [--ref FILE] [--no-rounds] [--app 1] [--prompts FILE;FILE..] [--copy-wide 0] [--corpus MIB]
//      [--retry 0|1|2]
// --plain: trunk8 and head8 only; default: the best settings of the README (trunk8, head8, head screen, trunk4 gdp,dsa
// with the calibrated side file, prompt_a8 2, prompt_moe4, prompt_t4x2, mtp 1 over 32,768 hot ids). --app 1: the App's
// settings (trunk8, head8, head screen, prompt_a8 2, prompt_moe4, kv8, moe_sparse, mtp 1 over 32,768 hot ids; no trunk4).
// --prompts: user messages from these files (UTF-8, for example the App's rewrite and edit tests), one request each,
// one after the other in the same engine, instead of the rename of --file. --copy-wide: engine.h copy_wide (lever 15).
// NIBBLER_NANO_ROUNDS=<file>: the engine writes a line per round (tools/nano/copy_model.py reads it).
// NIBBLER_NANO_COPY_TRACE=1: the engine prints its copy rounds per request.
// --corpus: engine.h copy_corpus_mib (lever 75, the copy corpus shared across requests). --retry 1: each request is sent
// a second time right after it (a client's retry: the same prompt and seed), 2: and a third time with a cache_salt (it
// neither reads nor adds to the corpus). A retry must write its first's tokens; with the corpus it keeps most of them
// as drafts (checked: at least half of its tokens, and more than its first kept), the salted one as few as its first.
// The engine gets the tokenizer, so the copy run has the copy views (levers 83-85; NIBBLER_NANO_COPY_VIEWS=0: none).
#include <algorithm>
#include <chrono>
#include <format>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include "src/nano/engine.h"
#include "src/nano/weights.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;

class Collect final : public Sink {
public:
    void progress(const Progress&) override {}
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo>) override {
        std::lock_guard lock(mu_);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    void done(Finish f) override {
        std::lock_guard lock(mu_);
        fin = f;
        finished = true;
        cv_.notify_all();
    }
    bool wait(int seconds) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(seconds), [&] { return finished; });
    }
    std::vector<int32_t> out;
    Finish fin;
    bool finished = false;

private:
    std::mutex mu_;
    std::condition_variable cv_;
};

uint64_t digest(const std::vector<int32_t>& v) {
    uint64_t h = 1469598103934665603ull;
    for (int32_t t : v) h = (h ^ static_cast<uint32_t>(t)) * 1099511628211ull;
    return h;
}

struct Run {
    std::vector<int32_t> out;
    double tok_s = 0;
    int drafted = 0, accepted = 0;
};

int run(int argc, char** argv) {
    nano::EngineOptions o;
    std::string file = "src/nano/head_screen.cu", from = "seeds", to = "probes";
    int copy = 16, n = 800, mtp = 1, sampled = 1, greedy = 1, copy_wide = 0, corpus = 0, retry = 0;
    bool plain = false, no_rounds = false, app = false;
    std::string save_file, ref_file, prompt_files;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--models" && has) o.model_dir = argv[++i];
        else if (a == "--copy" && has) copy = std::atoi(argv[++i]);
        else if (a == "--n" && has) n = std::atoi(argv[++i]);
        else if (a == "--file" && has) file = argv[++i];
        else if (a == "--from" && has) from = argv[++i];
        else if (a == "--to" && has) to = argv[++i];
        else if (a == "--mtp" && has) mtp = std::atoi(argv[++i]);
        else if (a == "--sampled" && has) sampled = std::atoi(argv[++i]);
        else if (a == "--greedy" && has) greedy = std::atoi(argv[++i]);
        else if (a == "--plain") plain = true;
        else if (a == "--no-rounds") no_rounds = true;   // debugging: the copy engine, but no copy window ever
        else if (a == "--save" && has) save_file = argv[++i];
        else if (a == "--ref" && has) ref_file = argv[++i];
        else if (a == "--app" && has) app = std::atoi(argv[++i]) != 0;
        else if (a == "--prompts" && has) prompt_files = argv[++i];
        else if (a == "--copy-wide" && has) copy_wide = std::atoi(argv[++i]);
        else if (a == "--corpus" && has) corpus = std::atoi(argv[++i]);
        else if (a == "--retry" && has) retry = std::clamp(std::atoi(argv[++i]), 0, 2);
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    auto read_file = [](const std::string& path, std::string& out) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        char buf[4096];
        for (size_t k; (k = std::fread(buf, 1, sizeof buf, f)) > 0;) out.append(buf, k);
        std::fclose(f);
        std::string clean;   // as the app would send it: no carriage returns
        for (char ch : out)
            if (ch != '\r') clean += ch;
        out = std::move(clean);
        return true;
    };
    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(o.model_dir, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    const std::string head = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]";
    std::vector<std::vector<int32_t>> prompts;   // one request each (per sampling kind)
    std::vector<std::string> pnames;
    if (prompt_files.empty()) {
        std::string clean;
        if (!read_file(file, clean)) return std::printf("FAIL cannot read %s\n", file.c_str()), 1;
        const std::string prompt = head + "```cpp\n" + clean + "\n```\n\nReturn the complete file, unchanged except that every " + from +
                                   " is renamed to " + to + ". Output only the code.[/INST]";
        prompts.emplace_back();
        tok.encode_with_special(prompt, prompts.back());
        pnames.push_back(file);
        std::printf("prompt: %s (%zu bytes), %zu tokens; rename %s -> %s; %d tokens at most\n", file.c_str(), clean.size(), prompts.back().size(),
                    from.c_str(), to.c_str(), n);
    } else {
        for (size_t p = 0; p < prompt_files.size();) {
            size_t q = prompt_files.find(';', p);
            if (q == std::string::npos) q = prompt_files.size();
            const std::string path = prompt_files.substr(p, q - p);
            p = q + 1;
            if (path.empty()) continue;
            std::string msg;
            if (!read_file(path, msg)) return std::printf("FAIL cannot read %s\n", path.c_str()), 1;
            prompts.emplace_back();
            tok.encode_with_special(head + msg + "[/INST]", prompts.back());
            pnames.push_back(path);
            std::printf("prompt: %s, %zu tokens; %d tokens at most\n", path.c_str(), prompts.back().size(), n);
        }
        if (prompts.empty()) return std::printf("FAIL no prompt in --prompts\n"), 1;
    }

    o.max_context = 16384;
    o.tokenizer = &tok;   // the copy views (levers 83-85) as the server has them; NIBBLER_NANO_COPY_VIEWS=0: none
    o.slots = 1;
    o.trunk8 = o.head8 = true;
    o.mtp = mtp;
    o.mtp_hot = mtp > 0 ? 32768 : 0;
    if (app) {
        o.head_screen = 16384;
        o.prompt_a8 = 2;
        o.prompt_moe4 = true;
        o.kv8 = true;
        o.moe_sparse = true;
    } else if (!plain) {
        o.head_screen = 16384;
        o.trunk4 = nano::kT4Gdp | nano::kT4Dsa;
#ifdef _WIN32
        o.trunk4_file = "D:\\Models\\nano-w4cal\\trunk-nvfp4.safetensors";
#else
        o.trunk4_file = "/mnt/d/Models/nano-w4cal/trunk-nvfp4.safetensors";
#endif
        o.prompt_a8 = 2;
        o.prompt_moe4 = true;
        o.prompt_t4x2 = true;
    }
    Sampling g;
    g.temperature = 0.0f;
    Sampling sp;
    sp.temperature = 1.0f, sp.min_p = 0.005f, sp.top_p = 1.0f, sp.seed = 42;
    std::vector<Sampling> kinds;
    std::vector<const char*> names;
    if (greedy) kinds.push_back(g), names.push_back("greedy");
    if (sampled) kinds.push_back(sp), names.push_back("sampled");
    // per request kind: the request, then its retries (--retry)
    const char* const sends[] = {"", "retry", "salted retry"};

    auto session = [&](int c, std::vector<Run>& runs) -> bool {
        nano::EngineOptions e = o;
        e.copy = c;
        e.copy_wide = copy_wide;
        e.copy_corpus_mib = c > 0 ? corpus : 0;
        if (no_rounds && c > 0) e.test_copy = [](SlotId, int32_t, std::span<int32_t>) { return 0; };
        auto eng = nano::open_engine(e);
        if (!eng) return std::printf("FAIL open (copy %d): %s\n", c, eng.error().message.c_str()), false;
        for (size_t pi = 0; pi < prompts.size(); ++pi)
        for (const Sampling& s : kinds)
        for (int send = 0; send <= retry; ++send) {
            Collect sink;
            RequestSpec r;
            r.ids = prompts[pi];
            r.sampling = s;
            r.max_tokens = n;
            if (send == 2) r.cache_salt = "salted";
            auto id = (*eng)->submit(r, &sink);
            if (!id || !sink.wait(200)) return std::printf("FAIL request (copy %d) did not finish\n", c), false;
            if (prompts.size() > 1) std::printf("request %zu: %s\n", runs.size() + 1, pnames[pi].c_str());
            Run x;
            x.out = sink.out;
            x.tok_s = sink.fin.predicted_ms > 0 ? (sink.fin.predicted_n - 1) * 1000.0 / sink.fin.predicted_ms : 0;
            x.drafted = sink.fin.draft_n, x.accepted = sink.fin.draft_accepted;
            runs.push_back(x);
        }
        return true;
    };
    std::vector<Run> runs;
    if (!session(copy, runs)) return 1;
    bool ok = true;
    std::vector<std::vector<int32_t>> ref;
    if (!ref_file.empty()) {   // the tokens of an earlier run: count, then the ids, per request kind
        std::FILE* f = std::fopen(ref_file.c_str(), "rb");
        if (!f) return std::printf("FAIL cannot read %s\n", ref_file.c_str()), 1;
        for (size_t k = 0; k < runs.size(); ++k) {
            int32_t m = 0;
            if (std::fread(&m, 4, 1, f) != 1 || m < 0) break;
            ref.emplace_back(static_cast<size_t>(m));
            if (m > 0 && std::fread(ref.back().data(), 4, static_cast<size_t>(m), f) != static_cast<size_t>(m)) break;
        }
        std::fclose(f);
        if (ref.size() != runs.size()) return std::printf("FAIL %s holds other requests\n", ref_file.c_str()), 1;
    }
    const size_t per_kind = static_cast<size_t>(retry) + 1;
    for (size_t k = 0; k < runs.size(); ++k) {
        const Run& x = runs[k];
        const size_t send = k % per_kind;
        std::printf("%-8s%s%s copy %d%s: %zu tokens, digest %016llx, %.1f tok/s, drafts %d, kept %d", names[(k / per_kind) % kinds.size()],
                    send ? " " : "", sends[send], copy, copy > 0 && corpus > 0 ? std::format(", corpus {} MiB", corpus).c_str() : "",
                    x.out.size(), static_cast<unsigned long long>(digest(x.out)), x.tok_s, x.drafted, x.accepted);
        if (send > 0) {   // a retry writes its first's tokens
            const Run& first = runs[k - send];
            const bool same = first.out == x.out;
            ok = ok && same;
            std::printf("; %s its first", same ? "same as" : "DIFFERS from");
            // the corpus: the retry copies its first (most of its tokens kept as drafts), the salted one does not read it
            if (copy > 0 && corpus > 0 && send == 1) {
                const bool kept = x.accepted * 2 >= static_cast<int>(x.out.size()) && x.accepted > first.accepted;
                ok = ok && kept;
                std::printf(" (%s from the corpus)", kept ? "copied" : "NOT COPIED");
            }
        }
        if (!ref.empty()) {
            const bool same = ref[k] == x.out;
            ok = ok && same;
            std::printf("; reference %016llx: %s", static_cast<unsigned long long>(digest(ref[k])), same ? "same" : "DIFFER");
            if (!same) {
                size_t i = 0;
                while (i < ref[k].size() && i < x.out.size() && ref[k][i] == x.out[i]) ++i;
                std::printf(" (first difference at token %zu)", i);
            }
        }
        std::printf("\n");
    }
    if (!save_file.empty()) {
        std::FILE* f = std::fopen(save_file.c_str(), "wb");
        if (!f) return std::printf("FAIL cannot write %s\n", save_file.c_str()), 1;
        for (const Run& x : runs) {
            const int32_t m = static_cast<int32_t>(x.out.size());
            std::fwrite(&m, 4, 1, f);
            std::fwrite(x.out.data(), 4, x.out.size(), f);
        }
        std::fclose(f);
    }
    if (!runs.empty()) {
        std::string first;
        const size_t m = std::min<size_t>(runs[0].out.size(), 80);
        tok.decode(std::span<const int32_t>(runs[0].out.data(), m), first);
        std::printf("--- the first %zu tokens (%s):\n%s\n---\n", m, names[0], first.c_str());
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
