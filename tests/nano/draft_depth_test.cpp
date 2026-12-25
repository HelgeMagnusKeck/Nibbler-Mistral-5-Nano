// draft_depth_test.cpp - nano_draft_depth_test: the MTP depth rule (src/nano/draft_depth.h) on the CPU: its parts, and
// simulated rounds against fixed depths 1..3. The simulation's costs and shares are made up from Flash's kernel times and
// a drafter that keeps a chosen part of its drafts: it checks that the rule finds the better depth, not a speed.
// Run: build/<name>/bin/nano_draft_depth_test (no GPU)
#include <cstdio>
#include <random>

#include "src/nano/draft_depth.h"

using fp4::nano::DraftDepth;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    failures += !ok;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

struct Costs {
    double base, row, draft;
};
constexpr Costs kFlash{47, 7, 2.2}, kNano{20, 3.6, 0.9};

// Shares of a text: `easy` of the drafts are nearly sure, the rest anywhere; a draft is right with chance skew(q).
struct Text {
    double easy;
    double skew;   // the true chance is q^skew: 1 as the head says, 2 a head too sure of itself
};

// tokens per second; depth 0: the rule
double simulate(const Costs& c, const Text& t, int slots, int depth, int rounds, double* rows_mean = nullptr) {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> noise(0, 0.5);
    DraftDepth p(kFlash.base, kFlash.row, kFlash.draft);   // always from Flash's guess: other costs must be learnt
    double ms = 0, tokens = 0, all = 0;
    for (int r = 0; r < rounds; ++r) {
        float q[32][3];
        bool right[32][3];
        for (int s = 0; s < slots; ++s)
            for (int k = 0; k < 3; ++k) {
                q[s][k] = static_cast<float>(u(rng) < t.easy ? 0.95 + 0.05 * u(rng) : 0.05 + 0.85 * u(rng));
                right[s][k] = u(rng) < std::pow(q[s][k], t.skew);
            }
        int made = depth, fed[32];
        if (depth == 0) {
            for (made = 1; made < 3; ++made) {
                double sum = 0;
                for (int s = 0; s < slots; ++s) {
                    double k = 1;
                    if (p.feed(false, q[s], made, slots, &k) == made) sum += p.worth(false, made, k, slots);
                }
                if (!p.more(sum, slots)) break;
            }
        }
        int rows = 0, got = 0;
        for (int s = 0; s < slots; ++s) {
            fed[s] = depth ? depth : p.feed(false, q[s], made, slots);
            rows += 1 + fed[s];
            int k = 0;
            while (k < fed[s] && right[s][k]) ++k;
            got += 1 + k;
            if (depth == 0) {
                for (int j = 0; j < made; ++j) p.made(j, q[s][j]);
                for (int j = 0; j < made && j <= k; ++j) p.seen(false, q[s][j], right[s][j]);
            }
        }
        const double step = c.base + c.row * rows + noise(rng), round = step + c.draft * made;
        if (depth == 0) {
            for (int j = 1; j < made; ++j) p.draft_took(c.draft);
            p.round(slots, rows, step, round, got);
        }
        if (r >= rounds / 10) ms += round, tokens += got, all += rows;   // the first tenth is learning
    }
    if (rows_mean) *rows_mean = all / (rounds - rounds / 10) / slots;
    return tokens / ms * 1000;
}

}  // namespace

int main() {
    {
        DraftDepth p(47, 7, 2.2);
        check(p.chance(false, 0.99f) > 0.9 && p.chance(false, 0.02f) < 0.1, "first guess follows the share");
        const float sure[3] = {0.99f, 0.99f, 0.99f}, weak[3] = {0.05f, 0.99f, 0.99f}, mid[3] = {0.99f, 0.05f, 0.99f};
        check(p.feed(false, sure, 3, 1) == 3, "sure drafts are all fed");
        check(p.feed(false, weak, 3, 1) == 0, "a weak first draft ends the window");
        check(p.feed(false, mid, 3, 1) == 1, "a weak second draft ends it after the first");
        check(p.feed(false, sure, 0, 1) == 0, "no drafts, one row");
        check(p.more(p.worth(false, 1, 0.95, 1), 1), "after a sure draft another pass pays");
        check(!p.more(p.worth(false, 1, 0.2, 1), 1), "after a doubtful one it does not");
        for (int i = 0; i < 300; ++i) p.seen(true, 0.99f, false);
        check(p.chance(true, 0.99f) < 0.1 && p.chance(false, 0.99f) > 0.9, "sampled and greedy are learnt apart");
        for (int i = 0; i < 400; ++i) p.round(1, 1 + i % 4, 30 + 2.0 * (1 + i % 4), 35, 2);
        check(std::fabs(p.row_ms() - 2) < 0.5 && std::fabs(p.step_ms(3) - 36) < 1, "a step's cost is learnt");
        DraftDepth o(47, 7, 2.2);
        for (int i = 0; i < 400; ++i) o.round(1, 4, 100, 105, 2);
        check(std::fabs(o.row_ms() - 7) < 0.01 && std::fabs(o.step_ms(4) - 100) < 0.01, "one width only: the slope keeps its first guess");
    }
    const Text texts[] = {{0.85, 1}, {0.6, 1}, {0.35, 1}, {0.1, 1}, {0.6, 2}};
    for (const auto& [name, c] : {std::pair{"Flash", kFlash}, std::pair{"Nano", kNano}})
        for (const int slots : {1, 4})
            for (const Text& t : texts) {
                double f[4], rows = 0, best = 0;
                for (int d = 1; d <= 3; ++d) f[d] = simulate(c, t, slots, d, 20000), best = std::max(best, f[d]);
                const double a = simulate(c, t, slots, 0, 20000, &rows);
                std::printf("  %-5s %d slots, %2.0f %% easy, skew %.0f: depth 1 %.1f, 2 %.1f, 3 %.1f; rule %.1f tok/s (%+.1f %% of the best, %+.1f %% of 3), %.2f rows a slot\n",
                            name, slots, 100 * t.easy, t.skew, f[1], f[2], f[3], a, 100 * (a / best - 1), 100 * (a / f[3] - 1), rows);
                check(a > 0.995 * best, "the rule is no worse than the best fixed depth");
            }
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
