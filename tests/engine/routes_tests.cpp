// routes_tests.cpp - the model view's host parts without a GPU: route_rows (which window row's experts belong to
// which token: chain, kept leaf, forced rows, the host cut, a slot's offset in the window) and the route log of
// src/server/routes.h (since rules, the 4,096-record ring, and one writer racing readers without a torn record).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "src/engine/route_rows.h"
#include "src/server/routes.h"

namespace {

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok && ++g_fails <= 40) std::printf("  FAIL %s\n", what);
    return ok;
}

using fp4::engine::WindowIn;
using fp4::engine::WindowOut;
using fp4::engine::route_rows;

void test_rows() {
    int rows[32];
    int32_t tok[32];
    // anchor 100 and drafts 101..104 at window rows 3..7; 3 rows kept (anchor, d_1, d_2): t_0 = 101, t_1 = 102, t_2 new
    const int32_t chain[] = {100, 101, 102, 103, 104};
    WindowIn in;
    in.tokens = chain;
    WindowOut o;
    o.keep = 3, o.emitted = 3;
    o.token[0] = 101, o.token[1] = 102, o.token[2] = 777;
    int n = route_rows(in, o, 3, 3, rows, tok);
    expect(n == 3 && rows[0] == 3 && rows[1] == 4 && rows[2] == 5 && tok[0] == 100 && tok[1] == 101 && tok[2] == 102,
           "chain: kept rows 0..2 with the anchor and the two kept drafts");
    // a delivered token later processed equals the token the row ran: row j >= 1 ran t_{j-1}
    expect(tok[1] == o.token[0] && tok[2] == o.token[1], "chain: row j ran t_{j-1}");
    // the host cut: only 1 token delivered -> rows 0 and 1 (t_0 went through row 1)
    n = route_rows(in, o, 3, 1, rows, tok);
    expect(n == 2 && tok[1] == 101, "host cut: rows beyond the delivered tokens are left out");
    // nothing kept (force_keep 0: a cancel) -> nothing
    o.keep = 0;
    expect(route_rows(in, o, 0, 5, rows, tok) == 0, "keep 0: no record");
    // a kept leaf: anchor 200, d_1 201, d_2 202, leaves 300, 301 after the chain; leaf 2 (301) taken -> keep 2
    const int32_t chain2[] = {200, 201, 202};
    const int32_t leaves[] = {300, 301};
    WindowIn in2;
    in2.tokens = chain2, in2.leaves = leaves;
    WindowOut o2;
    o2.keep = 2, o2.emitted = 2, o2.taken = 2;
    o2.token[0] = 301, o2.token[1] = 555;
    n = route_rows(in2, o2, 10, 2, rows, tok);
    expect(n == 2 && rows[0] == 10 && tok[0] == 200 && rows[1] == 10 + 3 + 1 && tok[1] == 301,
           "leaf taken: the leaf's own row (after the chain) ran t_0 = the leaf");
    // forced rows (ThinkControl): every row kept, delivered = forced ids + the model's choice
    const int32_t forced[] = {400, 401, 402};
    WindowIn in3;
    in3.tokens = forced;
    WindowOut o3;
    o3.keep = 3, o3.emitted = 0;
    n = route_rows(in3, o3, 0, 3, rows, tok);
    expect(n == 3 && tok[0] == 400 && tok[1] == 401 && tok[2] == 402 && rows[2] == 2, "forced: every row, its own token");
}

// The Nano form of a record (28 MoE layers x 10 of 512 experts); the Qwen form (bytes) records nothing in this fork.
constexpr int kExpertCells = fp4::kRouteLayers * fp4::kRouteTopK;
uint16_t pattern(uint64_t seq, int i) { return static_cast<uint16_t>((seq * 31 + static_cast<uint64_t>(i)) % fp4::kRouteExperts); }

void push_n(fp4::server::RouteLog& log, uint64_t n) {
    uint16_t ex[kExpertCells];
    for (uint64_t k = 0; k < n; ++k) {
        const uint64_t seq = log.head();
        for (int i = 0; i < kExpertCells; ++i) ex[i] = pattern(seq, i);
        log.push(seq * 7, static_cast<int32_t>(seq % 8), static_cast<int32_t>(seq), ex);
    }
}

bool intact(const fp4::RouteRecord& r) {
    if (r.request != r.seq * 7 || r.token != static_cast<int32_t>(r.seq) || r.slot != static_cast<int32_t>(r.seq % 8))
        return false;
    for (int i = 0; i < kExpertCells; ++i)
        if ((&r.experts[0][0])[i] != pattern(r.seq, i)) return false;
    return true;
}

void test_log() {
    using fp4::RouteRead;
    using fp4::RouteRecord;
    auto log = std::make_unique<fp4::server::RouteLog>();
    std::vector<RouteRecord> out(512);
    RouteRead rd;
    expect(!log->watched(), "a new log is not watched");
    size_t n = log->read(0, out, &rd);
    expect(n == 0 && rd.next == 1 && !rd.dropped, "empty log: nothing, next 1");
    expect(log->watched(), "a read marks the log watched");
    push_n(*log, 10);
    n = log->read(1, out, &rd);
    expect(n == 10 && out[0].seq == 1 && out[9].seq == 10 && rd.next == 11 && !rd.dropped, "since 1: all ten in order");
    bool ok = true;
    for (size_t i = 0; i < n; ++i) ok = ok && intact(out[i]);
    expect(ok, "records intact");
    n = log->read(11, out, &rd);
    expect(n == 0 && rd.next == 11 && !rd.dropped, "since next: nothing new");
    n = log->read(5, std::span<RouteRecord>(out.data(), 3), &rd);
    expect(n == 3 && out[0].seq == 5 && rd.next == 8, "max honoured, next after the last returned");
    push_n(*log, 100);   // 110 in all
    n = log->read(0, out, &rd);
    expect(n == 64 && out[0].seq == 47 && out[63].seq == 110 && rd.next == 111 && !rd.dropped, "since 0: the newest 64");
    n = log->read(500, out, &rd);
    expect(n == 64 && rd.dropped && rd.next == 111, "since ahead of the log: the newest 64, dropped");
    push_n(*log, 5000);   // 5110: the ring holds 1015..5110
    n = log->read(1, out, &rd);
    expect(n == 512 && rd.dropped && out[0].seq == 5111 - 4096 && rd.next == 5111 - 4096 + 512, "lapped: dropped, from the oldest kept");
    n = log->read(rd.next, out, &rd);
    expect(n == 512 && !rd.dropped && out[0].seq == 5111 - 4096 + 512, "then on without a gap");

    // one writer as fast as it can, two readers following: every record they get is whole, seqs ascending
    std::atomic<bool> stop{false};
    std::atomic<long long> got{0}, torn{0}, order{0};
    auto reader = [&] {
        std::vector<RouteRecord> buf(512);
        uint64_t since = log->head();
        while (!stop.load()) {
            RouteRead r;
            const size_t k = log->read(since, buf, &r);
            uint64_t last = 0;
            for (size_t i = 0; i < k; ++i) {
                if (!intact(buf[i])) ++torn;
                if (buf[i].seq <= last) ++order;
                last = buf[i].seq;
            }
            got += static_cast<long long>(k);
            since = r.next;
        }
    };
    std::thread r1(reader), r2(reader);
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(700)) push_n(*log, 64);
    stop = true;
    r1.join(), r2.join();
    std::printf("  race: %llu records written, %lld read, %lld torn, %lld out of order\n",
                static_cast<unsigned long long>(log->head() - 5111), got.load(), torn.load(), order.load());
    expect(got.load() > 1000 && torn.load() == 0 && order.load() == 0, "race: whole records, in order");
    // the cost of a push (the launch thread's share): 4 records a round in the real engine
    const int kN = 200000;
    const auto t1 = std::chrono::steady_clock::now();
    push_n(*log, kN);
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t1).count() / kN;
    std::printf("  push: %.0f ns per record (test pattern fill included)\n", ns);
    expect(ns < 2000, "push under 2 us");
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    test_rows();
    test_log();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("engine_routes_tests: %lld checks, %lld failed (%.1f s)\n", g_checks, g_fails, s);
    return g_fails == 0 ? 0 : 1;
}
