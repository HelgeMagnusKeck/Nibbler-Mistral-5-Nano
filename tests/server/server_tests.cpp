// server_tests.cpp - the server's tests: the HTTP API with the FakeEngine, over real sockets, in Mistral 5 Nano's
// tokens (the tokenizer from the checkpoint folder: NIBBLER_MODEL_DIR, else D:/Models/Mistral-5-Nano-95B-A7B-Preview).
// usage: server_tests [model dir] [golden] [routes] [errors] [stream] [cancel] [parallel] [curl] [dialects] [details]
//        [order] [think] [security] [curl2] [agents] [dashboard] [vision] [modelview] [salt] [nocache] [prediction]
//        [divergence] [toolrules] [fetchguard]
//        (none: all)
#include <cstdlib>
#include <cstring>
#include <string>

#include "tests/server/check.h"

int main(int argc, char** argv) {
    using namespace fp4::server::test;
    const char* names[] = {"golden", "routes",  "errors", "stream", "cancel",   "parallel", "curl",
                           "dialects", "details", "order", "think", "security", "curl2", "agents", "dashboard", "vision",
                           "modelview", "salt", "nocache", "prediction", "divergence", "toolrules",
                           "fetchguard"};
    constexpr int kSections = 23;
    bool want[kSections] = {};
    bool any = false;
    const char* env = std::getenv("NIBBLER_MODEL_DIR");
    std::string model = env && *env ? env : "D:/Models/Mistral-5-Nano-95B-A7B-Preview";
    for (int a = 1; a < argc; ++a) {
        bool known = false;
        for (int s = 0; s < kSections; ++s)
            if (std::strcmp(argv[a], names[s]) == 0) want[s] = known = any = true;
        if (!known) model = argv[a];
    }
    if (!any)
        for (bool& w : want) w = true;
    net_init();
    const double t0 = now_ms();
    fp4::text::Tokenizer tok;
    std::string err;
    if (!tok.load(model, &err)) {
        std::printf("cannot load the tokenizer from %s: %s\n", model.c_str(), err.c_str());
        return 1;
    }
    const std::string repo = FP4_REPO_DIR;
    if (want[0]) test_golden(tok, repo);
    if (want[1]) test_routes(tok, repo);
    if (want[2]) test_errors(tok);
    if (want[3]) test_stream(tok, repo);
    if (want[4]) test_cancel(tok);
    if (want[5]) test_parallel(tok);
    if (want[6]) test_curl(tok);
    if (want[7]) test_dialects(tok, repo);
    if (want[8]) test_dialect_details(tok);
    if (want[9]) test_tool_order(tok);
    if (want[10]) test_think(tok);
    if (want[11]) test_security(tok);
    if (want[12]) test_dialect_curl(tok);
    if (want[13]) test_agents(tok);
    if (want[14]) test_dashboard(tok);
    if (want[15]) test_vision(tok, repo);
    if (want[16]) test_model_view(tok);
    if (want[17]) test_cache_salt(tok);
    if (want[18]) test_cache_prompt(tok);
    if (want[19]) test_prediction(tok);
    if (want[20]) test_cache_divergence(tok);
    if (want[21]) test_tool_rules(tok);
    if (want[22]) test_fetch_guard();
    std::printf("server_tests: %lld checks, %lld failed (%.1f s)\n", g_tally.checks, g_tally.fails, (now_ms() - t0) / 1000);
    return g_tally.fails == 0 ? 0 : 1;
}
