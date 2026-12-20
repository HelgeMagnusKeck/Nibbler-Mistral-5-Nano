// prompt_long.cpp - prompt tok/s of the chunk path (Core::prompt) at long contexts, the measurement behind the QSA
// prompt work of M7 (the attention part grows with the context). One text of real tokens: chat/14's prompt and output,
// the 200 KB mix of tokenize_200kb.json, chat/13, 12, 11, repeated from the 200 KB mix when more is asked for.
//
//   prompt_long_tests [reps=R] n ...   tok/s of reading the first n tokens from position 0 (reset before each read),
//                                      median of R reads (default 1); default sizes 4096 32768 131072
//   file=<path>    the text instead: the file's bytes tokenized (plain text, no chat format), repeated from its start
//                  when more tokens are asked for than it holds
//   chunk=<rows>   CoreOptions::prompt_chunk (default 8192); nodraft: without the drafter
//   dump           after the last read, Core::qsa_dump (needs NIBBLER_DUMP_QSA=<dir>: the QSA pruning study)
//   decode=<N>     after the reads: a greedy Generator from the last n tokens (its own read of them), N tokens written;
//                  prints ms per round, rows and tokens per round, tok/s and a hash of the tokens (identity across
//                  builds and options: the decode speed at long context, src/kern/qsa README "Key16")
//   key16ab        with decode=: no plain reads; the engine opened twice in turn with CoreOptions::qsa_key16 0, then 1
//   key16ba        (key16ba: 1, then 0), each reading the last n and writing (src/kern/qsa README "Key16"); two such
//                  processes make A B B A. (A third Core::open in one process wrote other tokens, with and without
//                  Key16: something does not survive a second reopen, so no more than two.)
//   nolookup       decode without prompt-lookup drafts (DFlash 2 only: rounds of up to 8 rows, as new text; the
//                  repeated test text otherwise gives copy rounds of ~31 rows)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/engine/generate.h"
#include "src/text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool load_mix(std::vector<int32_t>& out) {
    std::string text;
    if (!read_file(std::string(FP4_REPO_DIR) + "/tests/golden/basalt/tokenize_200kb.json", text)) return false;
    json::Document d;
    json::ParseOptions po;
    po.max_nodes = 1u << 24;
    if (!d.parse(text, po)) return false;
    for (const auto& v : d.root()["tokens"].items()) out.push_back(static_cast<int32_t>(v.as_int64()));
    return !out.empty();
}

}  // namespace

int main(int argc, char** argv) {
    int reps = 1, chunk = 8192, decode = 0;
    bool dump = false, nodraft = false, nolookup = false, key16ab = false, key16ba = false;
    std::string file;
    std::vector<int> ns;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("reps=", 0) == 0) reps = std::max(1, std::atoi(a.c_str() + 5));
        else if (a.rfind("file=", 0) == 0) file = a.substr(5);
        else if (a.rfind("chunk=", 0) == 0) chunk = std::atoi(a.c_str() + 6);
        else if (a.rfind("decode=", 0) == 0) decode = std::max(0, std::atoi(a.c_str() + 7));
        else if (a == "dump") dump = true;
        else if (a == "nodraft") nodraft = true;
        else if (a == "nolookup") nolookup = true;
        else if (a == "key16ab") key16ab = true;
        else if (a == "key16ba") key16ab = key16ba = true;
        else ns.push_back(std::atoi(a.c_str()));
    }
    if (ns.empty()) ns = {4096, 32768, 131072};
    const int nmax = *std::max_element(ns.begin(), ns.end());

    std::vector<int32_t> seq, mix;
    if (!file.empty()) {
        std::string text, err;
        text::Tokenizer tok;
        if (!read_file(file, text) || !tok.load(model::dev_model_dir(), &err))
            return std::printf("ERROR: cannot read %s or the tokenizer (%s)\n", file.c_str(), err.c_str()), 1;
        std::vector<text::TokenId> ids;
        tok.encode(text, ids);
        const size_t distinct = ids.size();
        seq.assign(ids.begin(), ids.end());
        while (static_cast<int>(seq.size()) < nmax) seq.insert(seq.end(), ids.begin(), ids.end());
        std::printf("text %s: %zu bytes, %zu distinct tokens%s\n", file.c_str(), text.size(), distinct,
                    static_cast<size_t>(nmax) > distinct ? " (repeated from its start beyond that)" : "");
    }
    if (seq.empty()) {
        Golden g;
        if (!load_golden("chat/14_document_12000", g) || !load_mix(mix)) {
            std::printf("ERROR: cannot read the golden texts\n");
            return 1;
        }
        seq = g.prompt;
        seq.insert(seq.end(), g.output.begin(), g.output.end());
        seq.insert(seq.end(), mix.begin(), mix.end());
        for (const char* name : {"chat/13_document_6000", "chat/12_document_3000", "chat/11_document_1500"}) {
            Golden h;
            if (!load_golden(name, h)) return std::printf("ERROR: cannot read %s\n", name), 1;
            seq.insert(seq.end(), h.prompt.begin(), h.prompt.end());
        }
        while (static_cast<int>(seq.size()) < nmax) seq.insert(seq.end(), mix.begin(), mix.end());
    }

    engine::CoreOptions o;
    o.slots = 1;
    o.max_context = (nmax + decode + 255) / 256 * 256 + 256;
    const bool kv8 = (engine::stage2_from_env() & engine::kStageKv8) != 0;
    const char* k16 = std::getenv("NIBBLER_QSA_KEY16");   // Key16's copy counts in kv_gib: 660 B per token more
    const double k16b = key16ab || (k16 && std::string(k16) == "1") ? 660.0 : 0.0;
    o.kv_gib = std::max(1.25, o.max_context * ((kv8 ? 11680.0 : 21760.0) + k16b) / (1u << 30) + 0.05);
    o.verbose = false;
    o.prompt_chunk = chunk;
    if (nodraft) o.drafter = false;
    std::string err;
    engine::Core::pin_launch_thread();
    // greedy writing at the depth of the last read: the Generator reads it again (its own start)
    auto write = [&](engine::Core& core, const char* form) -> bool {
        const int n = ns.back();
        engine::GenConfig cfg;
        cfg.max_tokens = decode;
        cfg.n_ctx = o.max_context;
        cfg.draft = !nolookup;
        engine::Generator gen(core, 0);
        const auto t0 = Clock::now();
        if (!gen.start(std::span<const int32_t>(seq.data(), static_cast<size_t>(n)), cfg, nullptr, &err)) return false;
        const double read_s = secs(t0);
        std::vector<int32_t> toks;
        std::vector<double> ms;
        long rows = 0;
        const auto t1 = Clock::now();
        engine::Round rd;
        for (;;) {
            if (!gen.round(false, &rd, &err)) return false;
            toks.insert(toks.end(), rd.tokens.begin(), rd.tokens.end());
            ms.push_back(rd.ms);
            rows += rd.rows;
            if (rd.finish != engine::kFinishNone || static_cast<int>(toks.size()) >= decode) break;
        }
        const double wall = secs(t1);
        uint64_t h = 1469598103934665603ull;
        for (int32_t id : toks) h = (h ^ static_cast<uint32_t>(id)) * 1099511628211ull;
        std::vector<double> sm(ms);
        std::sort(sm.begin(), sm.end());
        double sum = 0;
        for (double x : ms) sum += x;
        std::printf("DECODE%s at %d tokens (read %.1f s, %.0f tok/s): %zu tokens in %zu rounds, %.2f rows and %.2f tokens per "
                    "round, round %.2f ms mean %.2f median, %.1f tok/s (wall %.2f s) | tokens hash %016llx\n",
                    form, n, read_s, n / read_s, toks.size(), ms.size(), static_cast<double>(rows) / ms.size(),
                    static_cast<double>(toks.size()) / ms.size(), sum / ms.size(), sm[sm.size() / 2], toks.size() / wall,
                    wall, static_cast<unsigned long long>(h));
        std::fflush(stdout);
        return true;
    };
    if (key16ab) {
        if (decode <= 0) return std::printf("ERROR: key16ab needs decode=<N>\n"), 1;
        for (int k = 0; k < 2; ++k) {
            const int form = key16ba ? 1 - k : k;
            o.qsa_key16 = form;
            const auto t = Clock::now();
            auto core = engine::Core::open(o, &err);
            if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
            std::printf("engine (qsa_key16 %d) ready in %.2f s, context %d, KV pool %.2f GiB\n", form, secs(t), o.max_context,
                        o.kv_gib);
            if (!write(*core, form ? " key16 on " : " key16 off")) return std::printf("ERROR: %s\n", err.c_str()), 1;
        }
        std::printf("RESULT PASS\n");
        return 0;
    }
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    std::printf("engine ready in %.2f s, prompt chunks up to %d rows, context %d, KV pool %.2f GiB\n", secs(t),
                core->prompt_chunk(), o.max_context, o.kv_gib);
    std::printf("prompt read through the chunk path (from position 0, reset before each read, median of %d):\n", reps);
    for (int n : ns) {
        std::vector<double> ts;
        for (int r = 0; r < reps; ++r) {
            if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            const auto t0 = Clock::now();
            if (!core->prompt(0, std::span<const int32_t>(seq.data(), static_cast<size_t>(n)), nullptr, &err))
                return std::printf("ERROR: %s\n", err.c_str()), 1;
            ts.push_back(secs(t0));
        }
        std::sort(ts.begin(), ts.end());
        const double s = ts[ts.size() / 2];
        std::printf("  %7d tokens: %9.1f ms  %7.0f tok/s  (best %.0f tok/s)\n", n, s * 1000, n / s, n / ts[0]);
        std::fflush(stdout);
    }
    if (decode > 0 && !write(*core, "")) return std::printf("ERROR: %s\n", err.c_str()), 1;
    if (dump) {
        if (!core->qsa_dump(0, &err)) return std::printf("ERROR: qsa_dump: %s\n", err.c_str()), 1;
        std::printf("qsa_dump: written (position %d)\n", core->position(0));
    }
    std::printf("RESULT PASS\n");
    return 0;
}
