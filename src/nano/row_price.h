// row_price.h - what one more row costs a verify step or a deeper draft pass (option mtp_auto, engine.cpp depth_more;
// lever 86): a line fitted to the recent rows and times, one RowPrice per number of writing slots for the steps and one
// for the passes. Host only and without the engine, so tests/nano/row_price_test.cpp checks it on the CPU.
#pragma once

#include <algorithm>

namespace fp4::nano {

// With the slots fixed a step is close to a line in its rows (nano_rows --shapes: 1 / 2 / 4 / 8 slots 1.6 / 1.5 / 1.3 /
// 1.1 ms a row); the price is the slope over the recent rounds, older ones fading by kFade each. Not the difference of
// two entries of a table by rows (RoundCost), as before: an entry holds one row count's own last few times, which
// scatter by 1.5-2.5 ms, more than a row costs, and a count that looks dear is not run again, so it keeps that time. A
// step or pass held up once (another program on the GPU: 25-30 ms) kept the drafts of all later rounds from being fed
// (README "A row's price from a line"). Here every round moves the whole line, a time counts at most kStall times what
// the line gives, and while the row counts hardly differ the slope goes back to the prior: no choice locks itself in.
class RowPrice {
public:
    // per_row: the price before the rounds tell, in ms; one: one row's time before any was measured (0: not known)
    explicit RowPrice(double per_row = 1.3, double one = 0) : prior_(per_row), one_(one) {}
    void add(int rows, double ms) {
        if (rows < 1 || !(ms > 0)) return;
        if (const double t = at(rows); t > 0) ms = std::min(ms, kStall * t);
        const double x = rows;
        w_ = w_ * kFade + 1, x_ = x_ * kFade + x, y_ = y_ * kFade + ms;
        xx_ = xx_ * kFade + x * x, xy_ = xy_ * kFade + x * ms;
    }
    // ms per row: never below 0 nor above the whole time by its rows (a model far smaller than the prior's)
    double per_row() const {
        if (w_ <= 0) return prior_;
        const double whole = y_ / x_, sxx = xx_ - x_ * x_ / w_, sxy = xy_ - x_ * y_ / w_;
        return std::clamp((sxy + kHold * std::min(prior_, whole)) / (sxx + kHold), 0.0, whole);
    }
    // ms of a step or pass of `rows` rows; 0: not known yet
    double at(int rows) const {
        if (w_ <= 0) return one_ > 0 ? one_ + prior_ * (rows - 1) : 0;
        return y_ / w_ + per_row() * (rows - x_ / w_);
    }

private:
    static constexpr double kFade = 0.98, kStall = 1.15;
    static constexpr double kHold = 30;   // the prior's weight, rows^2 of spread (a replay: 2 to 30, the same speed)
    double prior_, one_;
    double w_ = 0, x_ = 0, y_ = 0, xx_ = 0, xy_ = 0;
};

}  // namespace fp4::nano
