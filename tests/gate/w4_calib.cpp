// w4_calib.cpp - dense_w4 calibration statistics (debug; 2026-12-09, branch pr-w4cal): reads a text corpus through
// the engine's prompt chunks with NIBBLER_W4_HESS set, so the engine accumulates H = X^T X of every dense_w4 matrix
// input (engine hess_init / hess_dump), and writes them. The solver (tools/w4cal/w4cal.py) makes the NVFP4 side file.
// Loads the model: run through tools\gpu.ps1.
//
//   w4_calib <corpus> <out dir> [--stage <groups>] [--docs a-b] [--seq n] [--tokens n]
//
// corpus: UTF-8 documents separated by a line holding only the byte 0x1E; the chat markup's special tokens are read
// as special tokens. Each document is read on a fresh slot, cut into pieces of at most --seq tokens (default 8192;
// each piece from a fresh slot). --docs a-b: documents a..b only (0-based); --tokens n: stop after n tokens.
// --stage: NIBBLER_STAGE2 groups (default the serving set without dense_w4).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/text/tokenizer.h"

using namespace fp4;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: w4_calib <corpus> <out dir> [--stage <groups>] [--docs a-b] [--seq n] [--tokens n]\n");
        return 2;
    }
    const std::string corpus = argv[1], out_dir = argv[2];
    std::string stage = "gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8";
    long long d0 = 0, d1 = 1ll << 40, max_tokens = 1ll << 40;
    int seq = 8192;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--stage") stage = v;
        else if (a == "--docs") {
            d0 = std::atoll(v.c_str());
            const size_t p = v.find('-');
            d1 = p == std::string::npos ? d0 : std::atoll(v.c_str() + p + 1);
        } else if (a == "--seq") seq = std::atoi(v.c_str());
        else if (a == "--tokens") max_tokens = std::atoll(v.c_str());
        else {
            std::printf("unknown option %s\n", a.c_str());
            return 2;
        }
    }
    std::ifstream f(corpus, std::ios::binary);
    if (!f) {
        std::printf("ERROR: cannot read %s\n", corpus.c_str());
        return 1;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string all = ss.str();
    std::vector<std::string_view> docs;
    for (size_t p = 0; p < all.size();) {
        size_t e = all.find("\n\x1e\n", p);
        if (e == std::string::npos) e = all.size();
        if (e > p) docs.emplace_back(all.data() + p, e - p);
        p = e + 3;
    }
#ifdef _MSC_VER
    _putenv_s("NIBBLER_STAGE2", stage.c_str());
    _putenv_s("NIBBLER_W4_HESS", out_dir.c_str());
#else
    setenv("NIBBLER_STAGE2", stage.c_str(), 1);
    setenv("NIBBLER_W4_HESS", out_dir.c_str(), 1);
#endif
    engine::CoreOptions o;
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(o.model_dir, &err)) {
        std::printf("tokenizer: %s\n", err.c_str());
        return 1;
    }
    o.slots = 1;
    o.max_context = (seq + 256 + 255) / 256 * 256;
    o.kv_gib = 1.0;
    o.drafter = false;
    o.verbose = false;
    o.stage2 = static_cast<int>(engine::stage2_from_env());
    engine::Core::pin_launch_thread();
    const auto t0 = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    std::printf("w4_calib: %s, %zu documents in %s; engine ready in %.2f s\n", engine::stage_name(core->stage2()).c_str(),
                docs.size(), corpus.c_str(), std::chrono::duration<double>(Clock::now() - t0).count());
    const auto t1 = Clock::now();
    long long tokens = 0, pieces = 0, nd = 0;
    std::vector<int32_t> ids;
    for (long long i = d0; i <= d1 && i < static_cast<long long>(docs.size()) && tokens < max_tokens; ++i) {
        ids.clear();
        tok.encode_with_special(docs[static_cast<size_t>(i)], ids);
        ++nd;
        for (size_t p = 0; p < ids.size() && tokens < max_tokens; p += static_cast<size_t>(seq)) {
            const size_t n = std::min(ids.size() - p, static_cast<size_t>(seq));
            if (n < 16) break;   // too short to matter
            if (!core->reset(0, &err) ||
                !core->prompt(0, std::span<const int32_t>(ids.data() + p, n), [](int) { return true; }, &err)) {
                std::printf("ERROR: document %lld: %s\n", i, err.c_str());
                return 1;
            }
            tokens += static_cast<long long>(n), ++pieces;
        }
    }
    const double tr = std::chrono::duration<double>(Clock::now() - t1).count();
    std::printf("read %lld documents, %lld pieces, %lld tokens in %.1f s (%.0f tokens/s)\n", nd, pieces, tokens, tr, tokens / tr);
    const auto t2 = Clock::now();
    if (!core->hess_dump(&err)) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    std::printf("Hessians written to %s in %.1f s\nRESULT PASS\n", out_dir.c_str(),
                std::chrono::duration<double>(Clock::now() - t2).count());
    return 0;
}
