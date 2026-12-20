// text_tests: the tekken tokenizer against the test strings of docs/nano/10-tokenizer.md and the reference's golden
// file, properties (special tokens, round trips, the UTF-8 stream, random bytes, hostile input) and speed. Prints what
// it checked; exit 0 if everything passed.
//   text_tests [model dir] [tekken] [reference] [properties] [speed]      (no section named: all of them)
#include <cstdio>
#include <cstring>
#include <memory>

#include "tests/text/check.h"

#ifndef FP4_REPO_DIR
#error FP4_REPO_DIR must be set by CMake
#endif

int main(int argc, char** argv) {
    using namespace fp4::text;
    using namespace fp4::text::test;
    std::string model = default_model_dir();
    bool sections[4] = {};
    bool any = false;
    const char* names[4] = {"tekken", "reference", "properties", "speed"};
    for (int a = 1; a < argc; ++a) {
        bool known = false;
        for (int s = 0; s < 4; ++s)
            if (std::strcmp(argv[a], names[s]) == 0) sections[s] = known = any = true;
        if (!known) model = argv[a];
    }
    if (!any)
        for (bool& s : sections) s = true;
    const std::string repo = FP4_REPO_DIR;
    const std::string dir = repo + "/tests/text";
    const double t0 = now_s();

    Tokenizer tok;
    std::string error;
    double best = 1e9, first = 0;
    auto pin = std::make_unique<Pin>();  // load times compare only on one kind of core
    for (int i = 0; i < 5; ++i) {  // the first load reads the file from disk, the others from the file cache
        Tokenizer t;
        const double a = now_s();
        if (!t.load(model, &error)) {
            std::printf("FAIL load: %s\n", error.c_str());
            return 1;
        }
        const double took = now_s() - a;
        best = std::min(best, took);
        if (i == 0) {
            first = took;
            tok = std::move(t);
        }
    }
    pin.reset();
    std::printf("load %s/tekken.json: %d base tokens, %d special, longest token %zu bytes, %.1f ms (best of 5; first "
                "%.1f ms)\n",
                model.c_str(), tok.base_tokens(), tok.special_tokens(), tok.max_token_bytes(), best * 1e3, first * 1e3);

    if (sections[0]) test_tekken_goldens(tok, repo);
    if (sections[1]) test_reference_goldens(tok, dir);
    if (sections[2]) test_properties(tok);
    if (sections[3]) test_speed(tok, repo, dir);

    std::printf("%lld checks, %lld failed, %.1f s\n", g_tally.checks, g_tally.fails, now_s() - t0);
    std::printf("%s\n", g_tally.fails == 0 ? "PASS" : "FAIL");
    return g_tally.fails == 0 ? 0 : 1;
}
