// row_price_test.cpp - nano_row_price_test: the prices of a verify row and a draft pass for mtp_auto
// (src/nano/row_price.h) from made-up rounds, on the CPU: the slope through noise larger than itself, stalls, the
// rounds that locked the earlier table in, the way back to the prior, a model far smaller than the real one.
// Run: build\<name>\bin\nano_row_price_test.exe (no GPU, no model)
#include <algorithm>
#include <cstdio>
#include <random>

#include "src/nano/row_price.h"

namespace {

using fp4::nano::RowPrice;

int failures = 0, checks = 0;
void check(bool ok, const char* what, double got) {
    ++checks, failures += ok ? 0 : 1;
    std::printf("%s %s: %.2f ms\n", ok ? "ok  " : "FAIL", what, got);
}

}  // namespace

int main() {
    const RowPrice step, pass(0.05, 0.8);
    check(step.per_row() == 1.3 && step.at(4) == 0, "a step's row, nothing measured: the prior", step.per_row());
    check(pass.at(1) == 0.8, "a draft pass of one row, nothing measured: the prior", pass.at(1));

    // 4 slots, 5 .. 12 rows, a row 1.0 ms, steps scattered by 2 ms (as the server's round logs); then with 5 % of the
    // steps held up by 25 ms
    for (int stalls = 0; stalls < 2; ++stalls) {
        double lo = 1e9, hi = 0;
        for (unsigned seed = 1; seed <= 20; ++seed) {
            std::mt19937 g(seed);
            std::normal_distribution<double> noise(0.0, 2.0);
            RowPrice p;
            for (int k = 0; k < 400; ++k) {
                const int rows = 5 + static_cast<int>(g() % 8u);
                p.add(rows, 19.0 + 1.0 * rows + noise(g) + (stalls && g() % 20u == 0 ? 25.0 : 0.0));
                if (k >= 50) lo = std::min(lo, p.per_row()), hi = std::max(hi, p.per_row());
            }
        }
        std::printf("1.0 ms a row, 2 ms of scatter%s, 7,000 rounds:\n", stalls ? " and stalls" : "");
        check(lo > 0.3, "the lowest", lo);
        check(hi < 1.8, "the highest", hi);
    }

    // the rounds that locked the table in: a slow stretch with every row count, then a faster one of 6 and 8 rows.
    // The table kept 28.9 ms for 7 rows beside 24.5 for 6, so a 7th row looked 4.4 ms dear and was not tried again
    {
        std::mt19937 g(7);
        RowPrice p;
        for (int k = 0; k < 150; ++k) {
            const int rows = 5 + static_cast<int>(g() % 8u);
            p.add(rows, 1.15 * (18.0 + 1.1 * rows));
        }
        double worst = 0;
        for (int k = 0; k < 300; ++k) {
            const int rows = k % 4 == 0 ? 8 : 6;
            p.add(rows, 18.0 + 1.1 * rows);
            worst = std::max(worst, p.per_row());
        }
        check(worst < 2.2, "a faster stretch of few row counts, the highest", worst);
        check(p.per_row() > 1.0 && p.per_row() < 1.3, "and at its end", p.per_row());
    }

    // a draft pass held up by 33 ms, the first one measured or a later one: the next passes are not priced out
    {
        RowPrice p(0.05, 0.8);
        p.add(1, 33.0);
        check(p.at(1) < 1.0, "a draft pass after a first one of 33 ms", p.at(1));
        for (int k = 0; k < 60; ++k) p.add(1 + k % 4, 0.75 + 0.05 * (k % 4));
        p.add(1, 33.0);
        check(p.at(1) < 0.85, "after a later one of 33 ms", p.at(1));
        check(p.per_row() < 0.15, "a further row of it", p.per_row());
        for (int k = 0; k < 300; ++k) p.add(1, 1.6);   // really slower now: followed, if slowly
        check(p.at(1) > 1.45, "after 300 passes of 1.6 ms", p.at(1));
    }

    // one row count alone says nothing about a row's price: back to the prior, whatever was learnt before
    {
        RowPrice p;
        for (int k = 0; k < 100; ++k) p.add(4 + k % 9, 10.0 + 3.0 * (4 + k % 9));
        check(p.per_row() > 2.5, "3 ms a row learnt", p.per_row());
        for (int k = 0; k < 600; ++k) p.add(4, 22.0);
        check(p.per_row() > 1.25 && p.per_row() < 1.35, "then 600 rounds of 4 rows", p.per_row());
    }

    // the tests' truncated model: a step of 0.3 ms cannot have rows of 1.3 ms
    {
        RowPrice p;
        for (int k = 0; k < 50; ++k) p.add(3, 0.3);
        check(p.per_row() <= 0.1 + 1e-9, "a row of a 0.3 ms step with 3 rows", p.per_row());
        RowPrice q;   // times that fall with the rows (noise): never below 0
        for (int k = 0; k < 50; ++k) q.add(4 + k % 5, 30.0 - 3.0 * (k % 5));
        check(q.per_row() == 0.0, "falling times", q.per_row());
    }
    std::printf("%s: %d checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
