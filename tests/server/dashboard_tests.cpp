// dashboard_tests.cpp - the dashboard page (src/server/dashboard.html, compiled in): served at / and /dashboard as
// text/html with its policy, without a key even when the server has one (the data routes it reads still need it),
// behind the Host check without a key, and loading nothing from another site.
#include <string>
#include <string_view>

#include "tests/server/check.h"

namespace fp4::server::test {

void test_dashboard(const text::Tokenizer& tok) {
    const double t0 = now_ms();
    const long long f0 = g_tally.fails, c0 = g_tally.checks;
    FakeOptions fo;
    fo.decode_tok_s = 50000;
    std::string page;
    {
        Rig rig(tok, fo);
        HttpResult r = rig.get("/");
        page = r.body;
        expect(r.status == 200 && r.header("content-type").starts_with("text/html"), "GET /: %d %s", r.status,
               r.header("content-type").c_str());
        expect(page.starts_with("<!DOCTYPE html>") && page.find("id=\"nibbler-dashboard\"") != std::string::npos &&
                   page.find("</html>") != std::string::npos,
               "GET /: the page (%zu bytes)", page.size());
        const std::string csp = r.header("content-security-policy");
        expect(csp.find("default-src 'none'") != std::string::npos && csp.find("connect-src 'self'") != std::string::npos,
               "GET /: policy '%s'", csp.c_str());
        expect(r.header("cache-control") == "no-cache" && r.header("x-content-type-options") == "nosniff",
               "GET /: cache-control '%s'", r.header("cache-control").c_str());
        for (const char* path : {"/dashboard", "/dashboard/"}) {
            r = rig.get(path);
            expect(r.status == 200 && r.body == page, "GET %s: %d, same page %d", path, r.status, r.body == page);
        }
        r = request(rig.port, "HEAD", "/");
        expect((r.status == 200 || r.status == 0) && r.body.empty(), "HEAD /: %d, %zu bytes", r.status, r.body.size());
        // The routes the page reads, all there.
        for (const char* route : {"\"/props\"", "\"/slots\"", "\"/metrics\"", "\"/health\"", "\"/api/agents?window=\"",
                                  "\"/api/agents/detail?key=\""}) {
            expect(page.find(route) != std::string::npos, "the page reads %s", route);
            std::string path(route + 1);
            path.pop_back();
            if (path.ends_with("=")) path += path.find("detail") != std::string::npos ? "x" : "60";
            const int status = rig.get(path).status;
            expect(status == 200 || (path.find("detail") != std::string::npos && status == 404), "GET %s: %d",
                   path.c_str(), status);
        }
        // Every agent state the server sends has its colour and label; an error is red in the list and the panel head.
        for (const char* st : {"waiting", "reading", "thinking", "writing", "calling", "tool", "done", "error"})
            expect(page.find("    " + std::string(st) + ": { color: \"--") != std::string::npos, "the page knows the state %s", st);
        expect(page.find("error: { color: \"--critical\"") != std::string::npos &&
                   page.find(".state.error { color: var(--critical-text); }") != std::string::npos,
               "the page shows an error in red");
        // Nothing from another site: the only address in it is the SVG namespace.
        size_t at = 0, foreign = 0;
        while ((at = page.find("http", at)) != std::string::npos) {
            const std::string_view rest = std::string_view(page).substr(at);
            if (!rest.starts_with("http://www.w3.org/2000/svg") && !rest.starts_with("http\"") &&
                (rest.starts_with("http://") || rest.starts_with("https://") || rest.starts_with("http%3A")))
                ++foreign;
            at += 4;
        }
        expect(foreign == 0, "the page names no other site (%zu addresses)", foreign);
        // Without a key the Host check guards it like every route.
        r = request(rig.port, "GET", "/", {}, "Host: rebind.attacker.net\r\n");
        expect(r.status == 403, "GET / with a foreign Host: %d", r.status);
    }
    {   // with a key: the page loads without it, its data does not
        ServerConfig kc;
        kc.api_key = "secret";
        Rig keyed(tok, fo, kc);
        HttpResult r = keyed.get("/");
        expect(r.status == 200 && r.body == page, "with a key, GET / without it: %d", r.status);
        expect(keyed.get("/dashboard").status == 200, "with a key, GET /dashboard without it");
        for (const char* path : {"/props", "/slots", "/metrics", "/api/agents"}) {
            expect(keyed.get(path).status == 401, "with a key, GET %s without it is refused", path);
            r = request(keyed.port, "GET", path, {}, "Authorization: Bearer secret\r\n");
            expect(r.status == 200, "with a key, GET %s with it: %d", path, r.status);
        }
        r = request(keyed.port, "GET", "/", {}, "Host: lan-pc.example\r\n");
        expect(r.status == 200, "with a key, GET / from another PC's name: %d", r.status);
        expect(keyed.get("/health").status == 200, "with a key, /health (the page reads api_key there)");
    }
    std::printf("dashboard: page at / and /dashboard, policy, key rules, Host check: %lld checks, %lld failed (%.1f s)\n",
                g_tally.checks - c0, g_tally.fails - f0, (now_ms() - t0) / 1000);
    std::fflush(stdout);
}

}  // namespace fp4::server::test
