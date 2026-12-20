// tree_sim.cpp - replays `think_probe trace` files (the drafter's output for an anchor at every position, and the
// tokens the target samples) under the A13 window rule with and without a draft tree at the first position: the
// selector's second (and third) candidate for d1 as extra rows, the second with its own continuation drafts. Exact
// by construction (drafting never changes the tokens, design A14); only the round time is a model: T(R) =
// RoundCost::prior(R, drafter) + offset, rows above 1 scaled by `rowmul`. No GPU.
//
//   tree_sim <offset ms> <rowmul> <trace files ...>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

#include "src/engine/policy.h"

using namespace fp4::engine;

namespace {

struct Pos {
    int phase = 0, token = 0;
    int d[7]{};
    float q[7]{};
    int alt[8]{};
    float aq[8]{};
};

// P(t0 == alternative k) by the alternative's share, 16 bins, prior = the share worth 3 rounds, memory 96.
struct AltCal {
    std::array<double, 16> ok{}, bad{};
    AltCal() {
        for (int b = 0; b < 16; ++b) {
            const double p = std::clamp((b + 0.5) / 16 * 0.8, 0.02, 0.9);
            ok[b] = 3 * p, bad[b] = 3 * (1 - p);
        }
    }
    static int bin(float q) { return std::clamp(static_cast<int>(q * 16), 0, 15); }
    double chance(float q) const { return ok[bin(q)] / (ok[bin(q)] + bad[bin(q)]); }
    void update(float q, bool hit) {
        const int b = bin(q);
        (hit ? ok[b] : bad[b]) += 1;
        const double t = ok[b] + bad[b];
        if (t > 96) ok[b] *= 96 / t, bad[b] *= 96 / t;
    }
};

struct Stat {
    long rounds = 0, tokens = 0, rows = 0, alt_rows = 0, alt_hits = 0, alt3_hits = 0;
    double ms = 0;
};

enum Policy { kBase, kLeaf, kLeaf3, kChain, kChain3, kPolicies };
const char* kName[kPolicies] = {"base (A13)", "+ 2nd leaf", "+ 2nd, 3rd leaf", "+ 2nd chain", "+ 2nd chain, 3rd"};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) return std::printf("usage: tree_sim <offset ms> <rowmul> <trace files ...>\n"), 2;
    const double off = std::atof(argv[1]), rowmul = std::atof(argv[2]);
    auto T = [&](int R) {
        const double t1 = RoundCost::prior(1, true);
        return t1 + off + rowmul * (RoundCost::prior(R, true) - t1);
    };
    std::printf("T(R) ms: ");
    for (int R : {1, 2, 3, 4, 5, 6, 8, 12}) std::printf("%d:%.1f ", R, T(R));
    std::printf("\n");
    Stat total[kPolicies][2]{};
    for (int f = 3; f < argc; ++f) {
        std::vector<Pos> x;
        FILE* in = std::fopen(argv[f], "r");
        if (!in) return std::printf("cannot read %s\n", argv[f]), 1;
        for (;;) {
            Pos p;
            if (std::fscanf(in, "%d %d", &p.phase, &p.token) != 2) break;
            for (int& v : p.d) (void)std::fscanf(in, "%d", &v);
            for (float& v : p.q) (void)std::fscanf(in, "%f", &v);
            for (int& v : p.alt) (void)std::fscanf(in, "%d", &v);
            for (float& v : p.aq) (void)std::fscanf(in, "%f", &v);
            x.push_back(p);
        }
        std::fclose(in);
        const int N = static_cast<int>(x.size());
        // first-draft statistics over every position (the README's 55.6 % / 68.3 % / 74.3 %)
        long n1[2]{}, h1[2]{}, h2[2]{}, h3[2]{};
        for (int i = 0; i + 1 < N; ++i) {
            const int ph = x[i].phase, t = x[i + 1].token;
            ++n1[ph], h1[ph] += x[i].d[0] == t, h2[ph] += x[i].alt[0] == t, h3[ph] += x[i].alt[1] == t;
        }
        std::printf("%s: %d tokens\n", argv[f], N);
        for (int ph = 0; ph < 2; ++ph)
            if (n1[ph])
                std::printf("  %s: d1 = draw %.1f %%, 2nd %.1f %%, 3rd %.1f %% -> one, two, three candidates %.1f / %.1f / %.1f %%\n",
                            ph ? "answer" : "think", 100.0 * h1[ph] / n1[ph], 100.0 * h2[ph] / n1[ph], 100.0 * h3[ph] / n1[ph],
                            100.0 * h1[ph] / n1[ph], 100.0 * (h1[ph] + h2[ph]) / n1[ph], 100.0 * (h1[ph] + h2[ph] + h3[ph]) / n1[ph]);
        for (int pol = 0; pol < kPolicies; ++pol) {
            DraftCalibration cal, cal_alt;
            AltCal g2, g3;
            RoundCost unit;   // only for best_dflash's interface: T is ours
            Stat st[2]{};
            for (int i = 0; i + 1 < N;) {
                const Pos& p = x[i];
                const int left = N - 1 - i;   // tokens known after the anchor
                const int maxd = std::min(7, left - 1);
                double c[8]{1}, ca[7]{1};
                for (int j = 1; j <= 7; ++j) c[j] = c[j - 1] * cal.survival(true, p.q[j - 1]);
                for (int j = 1; j <= 6; ++j) ca[j] = ca[j - 1] * cal_alt.survival(true, p.aq[1 + j]);
                const double a2 = g2.chance(p.aq[0]), a3 = g3.chance(p.aq[1]);
                double best = 0;
                int bd = 0, balt = 0, bda = 0, b3 = 0;
                const bool leaf = pol != kBase, chain = pol == kChain || pol == kChain3, third = pol == kLeaf3 || pol == kChain3;
                for (int d = 0; d <= maxd; ++d) {
                    double e = 1;
                    for (int j = 1; j <= d; ++j) e += c[j];
                    for (int u = 0; u <= (leaf && d >= 1 && left >= 2 ? 1 : 0); ++u)
                        for (int da = 0; da <= (u && chain ? std::min(6, left - 2) : 0); ++da)
                            for (int u3 = 0; u3 <= (third && u ? 1 : 0); ++u3) {
                                double ee = e;
                                if (u) {
                                    double s = 1;
                                    for (int j = 1; j <= da; ++j) s += ca[j];
                                    ee += a2 * s;
                                }
                                if (u3) ee += a3;
                                const int R = 1 + d + (u ? 1 + da : 0) + u3;
                                const double v = ee / T(R);
                                if (v > best) best = v, bd = d, balt = u, bda = da, b3 = u3;
                            }
                }
                // outcome against the tokens the target samples
                const int t0 = x[i + 1].token;
                int e = 1, m = 0, ma = 0;
                bool hit2 = false, hit3 = false;
                if (bd >= 1 && p.d[0] == t0) {
                    m = 1;
                    while (m < bd && p.d[m] == x[i + 1 + m].token) ++m;
                    e = m + 1;
                } else if (balt && p.alt[0] == t0) {
                    hit2 = true;
                    while (ma < bda && p.alt[2 + ma] == x[i + 2 + ma].token) ++ma;
                    e = 2 + ma;
                } else if (b3 && p.alt[1] == t0) {
                    hit3 = true;
                    e = 2;
                }
                const int R = 1 + bd + (balt ? 1 + bda : 0) + b3;
                Stat& s = st[p.phase];
                ++s.rounds, s.tokens += e, s.rows += R, s.ms += T(R), s.alt_rows += R - 1 - bd, s.alt_hits += hit2, s.alt3_hits += hit3;
                cal.update(true, std::span<const float>(p.q, 7), bd, m, m < bd);
                if (hit2 && bda) cal_alt.update(true, std::span<const float>(p.aq + 2, 6), bda, ma, ma < bda);
                g2.update(p.aq[0], p.alt[0] == t0);
                g3.update(p.aq[1], p.alt[1] == t0);
                i += e;
            }
            for (int ph = 0; ph < 2; ++ph) {
                const Stat& s = st[ph];
                if (!s.rounds) continue;
                std::printf("  %-6s %-18s rounds %5ld  %.3f tok/round  %.2f rows/round (tree %.2f)  hits 2nd %ld 3rd %ld  %.1f tok/s\n",
                            ph ? "answer" : "think", kName[pol], s.rounds, double(s.tokens) / s.rounds,
                            double(s.rows) / s.rounds, double(s.alt_rows) / s.rounds, s.alt_hits, s.alt3_hits,
                            s.tokens * 1000.0 / s.ms);
                Stat& tt = total[pol][ph];
                tt.rounds += s.rounds, tt.tokens += s.tokens, tt.rows += s.rows, tt.ms += s.ms, tt.alt_rows += s.alt_rows;
                tt.alt_hits += s.alt_hits, tt.alt3_hits += s.alt3_hits;
            }
        }
    }
    std::printf("all files:\n");
    for (int ph = 0; ph < 2; ++ph)
        for (int pol = 0; pol < kPolicies; ++pol) {
            const Stat& s = total[pol][ph];
            if (!s.rounds) continue;
            const double base = total[0][ph].tokens * 1000.0 / total[0][ph].ms, v = s.tokens * 1000.0 / s.ms;
            std::printf("  %-6s %-18s %.3f tok/round  %.2f rows/round  %.1f tok/s (%+.1f %%)\n", ph ? "answer" : "think",
                        kName[pol], double(s.tokens) / s.rounds, double(s.rows) / s.rounds, v, 100.0 * (v / base - 1));
        }
    return 0;
}
