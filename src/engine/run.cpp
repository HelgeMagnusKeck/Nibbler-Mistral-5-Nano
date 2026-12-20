// run.cpp - nibbler-run.exe, the command-line runner: token ids or text in, the written tokens and the timing out
// (load, prompt read in chunks, decode rounds with DFlash 2 / prompt-lookup drafts, tok/s, tokens per round), plus the
// per-family GPU profile of one pass against the byte model. Runs on the GPU: start it through tools\gpu.ps1.
//
//   nibbler-run --ids 248045,846,198 [-n 64]          ids in, greedy continuation out
//   nibbler-run --text "<|im_start|>user\n..." [-n 64] [--temp 0.7 --seed 1]   text with special tokens parsed
//   nibbler-run --chat "Write a haiku" [-n 64]        one user turn in the chat format, thinking off
//   nibbler-run --profile [reps]                      ms per pass and its breakdown by kernel family, against the
//                                                     byte model and the measured read rate of the weights' memory
//   weights in the server's precision set (kStageServe) unless NIBBLER_STAGE2 / NIBBLER_STAGE choose another
//   options: --no-draft, --no-dflash, --no-lookup, --no-chunks, --max-window W, --ctx N, --kv-gib G, --quiet,
//            --models D, --model-dir D, --drafter-dir D, --w4-file F (as nibbler.exe: src/model/paths.h)
#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/engine/generate.h"
#include "src/engine/sampler.h"
#include "src/model/paths.h"
#include "src/text/tokenizer.h"

using namespace fp4;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// The folder of nibbler-run.exe: an installed copy finds its models in <exe dir>\..\models.
#ifdef _WIN32
std::filesystem::path exe_dir() {
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (n == 0 || n >= path.size()) return {};
    path.resize(n);
    return std::filesystem::path(path).parent_path();
}
#else
std::filesystem::path exe_dir() { return sys::exe_path().parent_path(); }
#endif

std::string unescape(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char c = s[++i];
            o += c == 'n' ? '\n' : c == 't' ? '\t' : c;
        } else {
            o += s[i];
        }
    }
    return o;
}

int usage() {
    std::printf(
        "nibbler-run - the runner (windows of up to 32 rows, DFlash 2 + prompt-lookup drafts, chunked prompt)\n"
        "  --ids a,b,c | --text T | --chat T   the prompt (text: special tokens parsed, \\n escapes)\n"
        "  -n N                                tokens to write (64); stops at <|im_end|> / <|endoftext|>\n"
        "  --temp T --seed S --top-k K --top-p P   sampling (default greedy)\n"
        "  --profile [reps]                    time one pass and each kernel family (default 20 reps)\n"
        "  (weights in the server's precision set unless NIBBLER_STAGE2 / NIBBLER_STAGE choose another)\n"
        "  --no-draft --max-window W           one row per round / at most W rows per round (default drafts, 32)\n"
        "  --no-dflash --no-lookup             drafts from prompt-lookup only / DFlash 2 only\n"
        "  --no-chunks                         prompt in 32-row windows instead of chunks of up to 4,096\n"
        "  --ctx N --kv-gib G --quiet\n"
        "  --models D                          models folder (D\\qwen4-nvfp4, D\\dflash2, D\\w4\\dense-nvfp4.safetensors;\n"
        "                                      default: the program's ..\\models if it exists, else this machine's folders)\n"
        "  --model-dir D --drafter-dir D --w4-file F   single paths instead of the ones in the models folder\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    engine::CoreOptions o;
    o.slots = 1;
    o.max_context = 32768;
    o.kv_gib = 1.0;
    // stage-2 groups as the server runs them (engine.cpp: serve_stage2) unless NIBBLER_STAGE2 / NIBBLER_STAGE choose
    o.stage2 = (std::getenv("NIBBLER_STAGE2") || std::getenv("NIBBLER_STAGE")) ? -1 : static_cast<int>(engine::serve_stage2());
    std::vector<int32_t> ids;
    std::string text;
    bool chat = false, have_text = false, profile = false;
    int n = 64, reps = 20, max_window = engine::kMaxWindow;
    bool draft = true, dflash = true, lookup = true, chunks = true;
    engine::SamplerParams sp;
    sp.temperature = 0.0f;
    model::ModelFlags mf;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--ids" && more) {
            for (const char* p = argv[++i]; *p;) {
                ids.push_back(static_cast<int32_t>(std::strtol(p, const_cast<char**>(&p), 10)));
                while (*p == ',' || *p == ' ') ++p;
            }
        } else if (a == "--text" && more) text = unescape(argv[++i]), have_text = true;
        else if (a == "--chat" && more) text = unescape(argv[++i]), have_text = true, chat = true;
        else if (a == "-n" && more) n = std::atoi(argv[++i]);
        else if (a == "--temp" && more) sp.temperature = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--seed" && more) sp.seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--top-k" && more) sp.top_k = std::atoi(argv[++i]);
        else if (a == "--top-p" && more) sp.top_p = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--profile") {
            profile = true;
            if (more && argv[i + 1][0] != '-') reps = std::atoi(argv[++i]);
        } else if (a == "--models" && more) mf.models = argv[++i];
        else if (a == "--model-dir" && more) mf.model_dir = argv[++i];
        else if (a == "--drafter-dir" && more) mf.drafter_dir = argv[++i];
        else if (a == "--w4-file" && more) mf.w4_file = argv[++i];
        else if (a == "--ctx" && more) o.max_context = std::atoi(argv[++i]);
        else if (a == "--kv-gib" && more) o.kv_gib = std::atof(argv[++i]);
        else if (a == "--quiet") o.verbose = false;
        else if (a == "--no-draft") draft = false;
        else if (a == "--no-dflash") dflash = false;
        else if (a == "--no-lookup") lookup = false;
        else if (a == "--no-chunks") chunks = false;
        else if (a == "--max-window" && more) max_window = std::atoi(argv[++i]);
        else return usage();
    }
    if (ids.empty() && !have_text && !profile) return usage();
    if (!engine::philox_selftest()) {
        std::printf("Philox known-answer vectors FAIL\n");
        return 1;
    }
    const model::ModelPaths mp = model::find_models(mf, exe_dir());
    o.model_dir = mp.model_dir, o.drafter_dir = mp.drafter_dir, o.w4_file = mp.w4_file;
    if (o.verbose) std::printf("model files: %s\n", model::describe_models(mp).c_str());
    if (const std::string missing = model::missing_model_file(mp, true, o.drafter); !missing.empty()) {
        std::printf("ERROR: %s", missing.c_str());
        return 1;
    }

    text::Tokenizer tok;
    std::string err;
    if (!tok.load(o.model_dir, &err)) {
        std::printf("tokenizer: %s\n", err.c_str());
        return 1;
    }
    if (have_text) {
        if (chat) text = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        tok.encode_with_special(text, ids);
    }

    const auto t_open = Clock::now();
    engine::Core::pin_launch_thread();
    auto core = engine::Core::open(o, &err);
    if (!core) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    std::printf("engine ready in %.2f s (load %.2f s)\n", ms_since(t_open) / 1000.0, core->load_seconds());

    if (profile) {
        engine::Profile pf;
        if (!core->profile(0, reps, &pf, &err)) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
        const double gbs = 280.0;   // what reads reach on this machine (272-297 GB/s)
        std::printf("\none decode pass (W = 1, position 4), median of %d graph launches, %s:\n", reps,
                    engine::stage_name(core->stage2()).c_str());
        std::printf("  full pass %.3f ms (%d graph nodes), without final mixer + head %.3f ms\n", pf.pass_ms, pf.kernels,
                    pf.body_ms);
        std::printf("  byte model: %.3f GB per pass = %.3f ms at %.0f GB/s -> pass at %.1f GB/s (%.0f %% of the model)\n",
                    pf.bytes / 1e9, pf.bytes / 1e9 / gbs * 1e3, gbs, pf.bytes / 1e9 / (pf.pass_ms / 1e3),
                    100.0 * (pf.bytes / 1e9 / gbs * 1e3) / pf.pass_ms);
        std::printf("  measured read rate (best plain read of 1 GiB of the weights' memory): %.1f GB/s -> %.3f ms for the"
                    " pass's bytes; the pass runs at %.1f %% of it (one token per pass: at most %.1f tok/s)\n",
                    pf.read_gbps, pf.bytes / 1e9 / pf.read_gbps * 1e3,
                    100.0 * (pf.bytes / 1e9 / pf.read_gbps * 1e3) / pf.pass_ms, pf.read_gbps / (pf.bytes / 1e9));
        std::printf("\n  %-36s %7s %9s %9s %9s %8s\n", "family alone (own graph)", "kernels", "ms", "MB", "model ms", "GB/s");
        double sum = 0;
        for (const auto& f : pf.families) {
            sum += f.ms;
            std::printf("  %-36s %7d %9.3f %9.1f %9.3f %8.1f\n", f.name.c_str(), f.kernels, f.ms, f.bytes / 1e6,
                        f.bytes / 1e9 / gbs * 1e3, f.bytes / 1e9 / (f.ms / 1e3));
        }
        std::printf("  %-36s %7s %9.3f   (full pass %.3f ms)\n", "sum of the families", "", sum, pf.pass_ms);
    }

    if (!ids.empty()) {
        // prompt in chunks, then decode rounds with DFlash 2 / prompt-lookup drafts (generate.h)
        engine::GenConfig cfg;
        cfg.sampling.temperature = sp.temperature, cfg.sampling.top_p = sp.top_p, cfg.sampling.min_p = sp.min_p;
        cfg.sampling.top_k = sp.top_k, cfg.sampling.seed = sp.seed;
        cfg.max_tokens = n;
        cfg.draft = draft && lookup;
        cfg.dflash = draft && dflash;
        cfg.prompt_chunks = chunks;
        cfg.max_window = max_window;
        engine::Generator gen(*core, 0);
        std::printf("\nprompt: %zu tokens\n", ids.size());
        const auto t0 = Clock::now();
        if (!gen.start(ids, cfg, nullptr, &err)) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
        const double prompt_ms = ms_since(t0);
        std::vector<int32_t> out;
        std::vector<double> round_ms;
        int rows_sum = 0;
        engine::Round rd;
        const auto t1 = Clock::now();
        for (;;) {
            if (!gen.round(false, &rd, &err)) {
                std::printf("ERROR: %s\n", err.c_str());
                return 1;
            }
            out.insert(out.end(), rd.tokens.begin(), rd.tokens.end());
            round_ms.push_back(rd.ms);
            rows_sum += rd.rows;
            if (rd.finish != engine::kFinishNone) break;
        }
        const double decode_ms = ms_since(t1);
        std::printf("ids:");
        for (int32_t t : out) std::printf(" %d", t);
        std::string s;
        tok.decode(out, s);
        std::printf("\ntext: %s\n", s.c_str());
        std::sort(round_ms.begin(), round_ms.end());
        std::printf("\nprompt %zu tokens in %.1f ms (%.1f tok/s, windows of up to 32 rows)\n", ids.size(), prompt_ms,
                    ids.size() * 1000.0 / prompt_ms);
        std::printf("decode: %zu tokens in %d rounds, %.1f ms: %.2f tok/s; %.2f tokens and %.2f rows per round, drafts "
                    "%lld offered %lld kept; round (host) median %.3f ms, min %.3f, max %.3f\n",
                    out.size(), gen.rounds(), decode_ms, out.size() * 1000.0 / decode_ms,
                    static_cast<double>(out.size()) / gen.rounds(), static_cast<double>(rows_sum) / gen.rounds(),
                    static_cast<long long>(gen.drafts_offered()), static_cast<long long>(gen.drafts_accepted()),
                    round_ms[round_ms.size() / 2], round_ms.front(), round_ms.back());
    }
    std::fflush(stdout);
    return 0;
}
