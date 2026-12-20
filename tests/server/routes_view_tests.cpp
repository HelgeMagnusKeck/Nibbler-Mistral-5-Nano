// routes_view_tests.cpp - GET /api/routes, the model view, with the FakeEngine: the answer's form, the records of a
// request against the tokens it wrote (the experts that processed each token: its last prompt token, then every
// written token but the last), seq continuity while a request runs, since = 0, the 512 cap, a lapped ring (dropped),
// a bad since, and the key rule.
#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "tests/server/check.h"

namespace fp4::server::test {

namespace {

struct Routes {
    int status = 0;
    J j;
    int64_t next = 0;
    bool dropped = false;
    std::vector<const json::Value*> tokens;
};

Routes get_routes(Rig& rig, std::string_view query, std::string_view extra = {}) {
    Routes r;
    const HttpResult h = request(rig.port, "GET", "/api/routes" + std::string(query), {}, extra);
    r.status = h.status;
    if (h.status != 200 || !r.j.parse(h.body)) return r;
    r.next = r.j["next"].as_int64();
    r.dropped = r.j["dropped"].as_bool();
    for (const json::Value& t : r.j["tokens"].items()) r.tokens.push_back(&t);
    return r;
}

// Mistral 5 Nano's geometry (engine_api.h): 280 ints, each of the 28 layers' 10 distinct and < 512.
bool route_ok(const json::Value& t) {
    const auto ex = t["experts"].items();
    if (ex.size() != static_cast<size_t>(kRouteLayers * kRouteTopK)) return false;
    for (int l = 0; l < kRouteLayers; ++l) {
        bool seen[kRouteExperts] = {};
        for (int k = 0; k < kRouteTopK; ++k) {
            const json::Value& v = ex[static_cast<size_t>(l * kRouteTopK + k)];
            if (!v.is_int64() || v.as_int64() < 0 || v.as_int64() >= kRouteExperts || seen[v.as_int64()]) return false;
            seen[v.as_int64()] = true;
        }
    }
    return true;
}

std::string completion(int tokens, int max_tokens) {
    return "{\"prompt\": \"Count for me fake:tokens=" + std::to_string(tokens) + "\", \"max_tokens\": " +
           std::to_string(max_tokens) + ", \"temperature\": 0}";
}

}  // namespace

void test_model_view(const text::Tokenizer& tok) {
    const double t0 = now_ms();
    const long long f0 = g_tally.fails, c0 = g_tally.checks;
    FakeOptions fo;
    fo.decode_tok_s = 200000;
    fo.tokens_per_round = 16;
    {
        Rig rig(tok, fo);
        Routes r = get_routes(rig, "");
        expect(r.status == 200 && r.j["layers"].as_int64() == 28 && r.j["experts"].as_int64() == 512 && r.next == 1 &&
                   !r.dropped && r.j["tokens"].is_array() && r.tokens.empty(),
               "empty: %d next %lld", r.status, static_cast<long long>(r.next));

        // one request of 40 tokens and its end token: 41 records, the prompt's last token first
        const HttpResult c = rig.post("/v1/completions", completion(40, 100));
        J cj(c.body);
        const std::string text = cj.ok ? std::string(cj["choices"].items()[0]["text"].as_string()) : "";
        r = get_routes(rig, "?since=1");
        expect(r.status == 200 && r.tokens.size() == 41 && r.next == 42 && !r.dropped, "one request: %zu records, next %lld",
               r.tokens.size(), static_cast<long long>(r.next));
        const HttpResult tk = rig.post("/tokenize", "{\"content\": \"Count for me fake:tokens=40\"}");
        J tj(tk.body);
        const auto pids = tj["tokens"].items();
        if (r.tokens.size() == 41 && !pids.empty()) {
            expect((*r.tokens[0])["id"].as_int64() == pids.back().as_int64(), "the first record is the prompt's last token");
            std::string joined;
            bool seq_ok = true, form_ok = true;
            const int64_t req = (*r.tokens[0])["request"].as_int64();
            for (size_t i = 0; i < r.tokens.size(); ++i) {
                const json::Value& t = *r.tokens[i];
                seq_ok = seq_ok && t["seq"].as_int64() == static_cast<int64_t>(i) + 1 && t["request"].as_int64() == req;
                form_ok = form_ok && route_ok(t) && t["slot"].as_int64() >= 0 && t["text"].is_string();
                if (i > 0) joined += t["text"].as_string();
            }
            expect(seq_ok, "seqs 1..41, one request");
            expect(form_ok, "every record: 28 x 10 distinct experts < 512, a slot, a text");
            expect(!text.empty() && joined == text, "the records after the first spell the written text (%zu / %zu bytes)",
                   joined.size(), text.size());
        }
        r = get_routes(rig, "?since=42");
        expect(r.status == 200 && r.tokens.empty() && r.next == 42 && !r.dropped, "since next: nothing new");

        // seq continuity while a request runs: poll with next as a viewer does
        std::atomic<bool> done{false};
        rig.engine->set_speed(20000, 6500);
        std::thread writer([&] {
            rig.post("/v1/completions", completion(600, 700));
            done = true;
        });
        int64_t since = 42, expect_seq = 42, polls = 0, got = 0;
        bool contiguous = true, any_drop = false;
        for (bool last = false; !last;) {
            last = done.load();   // one more poll after the request ended
            Routes p = get_routes(rig, "?since=" + std::to_string(since));
            ++polls;
            if (p.status != 200) {
                contiguous = false;
                break;
            }
            for (const json::Value* t : p.tokens) {
                contiguous = contiguous && (*t)["seq"].as_int64() == expect_seq++;
                ++got;
            }
            any_drop = any_drop || p.dropped;
            since = p.next;
        }
        writer.join();
        expect(contiguous && !any_drop && got == 601 && since == 42 + 601, "polling: %lld records in %lld polls, contiguous %d",
               static_cast<long long>(got), static_cast<long long>(polls), contiguous);
        rig.engine->set_speed(200000, 6500);

        // since = 0: the newest 64; the 512 cap from an old since
        r = get_routes(rig, "?since=0");
        expect(r.tokens.size() == 64 && r.next == 643 && (*r.tokens[63])["seq"].as_int64() == 642 && !r.dropped,
               "since 0: the newest 64 (%zu, next %lld)", r.tokens.size(), static_cast<long long>(r.next));
        r = get_routes(rig, "?since=1");
        expect(r.tokens.size() == 512 && r.next == 513 && !r.dropped && (*r.tokens[0])["seq"].as_int64() == 1,
               "since 1: capped at 512, next 513 (%zu, %lld)", r.tokens.size(), static_cast<long long>(r.next));
        r = get_routes(rig, "?since=9999");
        expect(r.tokens.size() == 64 && r.dropped && r.next == 643, "since ahead: the newest 64, dropped");

        // lapped: past the ring's 4,096 records the oldest are gone
        rig.post("/v1/completions", completion(4000, 4100));   // 4,001 more: 4,643 in all
        r = get_routes(rig, "?since=1");
        expect(r.tokens.size() == 512 && r.dropped && (*r.tokens[0])["seq"].as_int64() == 4643 - 4096 + 1,
               "lapped: dropped, from the oldest kept (%lld)", r.tokens.empty() ? -1LL : static_cast<long long>((*r.tokens[0])["seq"].as_int64()));
        r = get_routes(rig, "?since=" + std::to_string(r.next));
        expect(r.tokens.size() == 512 && !r.dropped, "then on without a gap");

        for (const char* bad : {"?since=abc", "?since=-1", "?since=99999999999999999999999"})
            expect(get_routes(rig, bad).status == 400, "GET /api/routes%s: 400", bad);
    }
    {   // the key rule of the other /api routes
        ServerConfig kc;
        kc.api_key = "secret";
        Rig rig(tok, fo, kc);
        expect(get_routes(rig, "").status == 401, "with a key: 401 without it");
        expect(get_routes(rig, "", "Authorization: Bearer secret\r\n").status == 200, "with a key: 200 with it");
        expect(get_routes(rig, "", "x-api-key: secret\r\n").status == 200, "with a key: 200 with x-api-key");
    }
    std::printf("model view (/api/routes): %lld checks, %lld failed (%.1f s)\n", g_tally.checks - c0, g_tally.fails - f0,
                (now_ms() - t0) / 1000);
}

}  // namespace fp4::server::test
