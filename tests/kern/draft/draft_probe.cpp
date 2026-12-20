// draft_probe.cpp - the drafter inside the engine, measured the way tools/ref/drafter_ref.py `accept` measures it:
// greedy one-row rounds with the DFlash 2 block in every round, so there is a block (7 drafts) at every reply
// position; drafts kept per block against the engine's own greedy reply, per slot, and the loop of spec 08 4.7 (all
// 7 drafts offered every round). Optionally writes every block's drafts and shares q for tools that compare them with
// the reference. Loads the model: run through tools\gpu.ps1.
//
//   draft_probe <golden case> [tokens] [out.txt]      e.g. draft_probe chat/03_code_python 96
//   draft_probe <case>,<case>,... [tokens]           several cases with one model load, then the pooled numbers
//   DRAFT_LATTICE=<prefix>: also writes per case <prefix><case, '/' -> '_'>.bin, the input of tools/treecut (the
//   layer-5 tree-cut study): int32 count, then per reply position int32 token, int32 cand[7][16], f32 lattice[7][16][16]
//   (the drafter's block for that token as anchor; Core::draft_lattice).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <span>
#include <vector>

#include "src/engine/core.h"
#include "tests/forward/common.h"

using namespace fp4;

struct Pool {
    double kept = 0;
    int blocks = 0, rounds = 0, emitted = 0;
};

static int run_case(engine::Core* core, const std::string& name, int want, const char* out_path, Pool& pool) {
    ftest::Golden g;
    if (!ftest::load_golden(name, g)) {
        std::printf("ERROR: cannot read golden %s\n", name.c_str());
        return 1;
    }
    std::string err;
    if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
    const std::span<const int32_t> prompt(g.prompt);
    const int body = static_cast<int>(prompt.size()) - 1;
    engine::WindowOut wo[1];
    if (body > engine::kMaxWindow) {
        if (!core->prompt(0, prompt.first(static_cast<size_t>(body)), nullptr, &err))
            return std::printf("ERROR: %s\n", err.c_str()), 1;
    } else {
        for (int i = 0; i < body;) {
            const int n = std::min(engine::kMaxWindow, body - i);
            const engine::WindowIn wi{0, prompt.subspan(static_cast<size_t>(i), static_cast<size_t>(n))};
            if (!core->window(std::span(&wi, 1), engine::Mode::prompt, wo, &err))
                return std::printf("ERROR: %s\n", err.c_str()), 1;
            i += n;
        }
    }
    int32_t anchor = prompt.back();
    std::vector<int32_t> reply;
    std::vector<std::array<int32_t, 7>> drafts;
    std::vector<std::array<float, 7>> qs;
    FILE* lat = nullptr;
    if (const char* pre = std::getenv("DRAFT_LATTICE")) {
        std::string path = std::string(pre) + name;
        for (char& ch : path) if (ch == '/') ch = '_';
        path += ".bin";
        lat = std::fopen(path.c_str(), "wb");
        if (!lat) return std::printf("ERROR: cannot write %s\n", path.c_str()), 1;
        const int32_t zero = 0;
        std::fwrite(&zero, 4, 1, lat);
    }
    int32_t lc[7 * 16];
    float lv[7 * 16 * 16];
    int32_t lat_n = 0;
    for (int i = 0; i < want; ++i) {
        const int32_t row[1] = {anchor};
        engine::WindowIn wi{0, std::span<const int32_t>(row, 1)};
        wi.draft = true;
        if (!core->window(std::span(&wi, 1), engine::Mode::decode, wo, &err))
            return std::printf("ERROR: %s\n", err.c_str()), 1;
        const int32_t t = wo[0].token[0];
        reply.push_back(t);
        std::array<int32_t, 7> d{};
        std::array<float, 7> q{};
        for (int j = 0; j < 7; ++j) d[static_cast<size_t>(j)] = wo[0].draft[j], q[static_cast<size_t>(j)] = wo[0].draft_q[j];
        drafts.push_back(d);
        qs.push_back(q);
        if (lat) {
            if (!core->draft_lattice(0, lc, lv, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            std::fwrite(&t, 4, 1, lat);
            std::fwrite(lc, 4, 7 * 16, lat);
            std::fwrite(lv, 4, 7 * 16 * 16, lat);
            ++lat_n;
        }
        anchor = t;
        if (t == engine::kEndOfTurn || t == engine::kEndOfText) break;
    }
    if (lat) {
        std::fseek(lat, 0, SEEK_SET);
        std::fwrite(&lat_n, 4, 1, lat);
        std::fclose(lat);
    }
    const int L = static_cast<int>(reply.size());
    int same = 0;
    while (same < L && same < static_cast<int>(g.output.size()) && reply[static_cast<size_t>(same)] == g.output[static_cast<size_t>(same)])
        ++same;
    // block at reply index i: anchor reply[i], drafts for reply[i+1 .. i+7]
    double kept_sum = 0, slot_ok[7]{}, qsum = 0;
    int full = 0;
    for (int i = 0; i + 7 < L; ++i, ++full) {
        int k = 0;
        while (k < 7 && drafts[static_cast<size_t>(i)][static_cast<size_t>(k)] == reply[static_cast<size_t>(i + 1 + k)]) ++k;
        kept_sum += k;
        for (int j = 0; j < 7; ++j)
            slot_ok[j] += drafts[static_cast<size_t>(i)][static_cast<size_t>(j)] == reply[static_cast<size_t>(i + 1 + j)];
        qsum += qs[static_cast<size_t>(i)][0];
    }
    // the loop of spec 08 4.7: the first round has no drafts (one token); then every round offers 7
    int rounds = 1, emitted = 1;
    for (int i = 0; i < L - 1;) {
        const int avail = std::min(7, L - 1 - i);
        int k = 0;
        while (k < avail && drafts[static_cast<size_t>(i)][static_cast<size_t>(k)] == reply[static_cast<size_t>(i + 1 + k)]) ++k;
        const int adv = std::min(k + 1, L - 1 - i);
        ++rounds, emitted += adv, i += adv;
    }
    std::printf("%s: prompt %zu, reply %d tokens (= golden for %d); blocks with 7 targets %d: drafts kept per block "
                "%.2f of 7; slot 0..6 equal:",
                name.c_str(), g.prompt.size(), L, same, full, full ? kept_sum / full : 0.0);
    for (double v : slot_ok) std::printf(" %.2f", full ? v / full : 0.0);
    std::printf("; loop %d rounds, AL %.2f (without the first round %.2f); mean q of slot 0 %.2f\n", rounds,
                double(emitted) / rounds, rounds > 1 ? double(emitted - 1) / (rounds - 1) : 0.0, full ? qsum / full : 0.0);
    pool.kept += kept_sum, pool.blocks += full, pool.rounds += rounds, pool.emitted += emitted;
    if (out_path) {
        FILE* f = std::fopen(out_path, "w");
        if (!f) return std::printf("ERROR: cannot write %s\n", out_path), 1;
        for (int i = 0; i < L; ++i) {
            std::fprintf(f, "%d %d", i, reply[static_cast<size_t>(i)]);
            for (int j = 0; j < 7; ++j) std::fprintf(f, " %d", drafts[static_cast<size_t>(i)][static_cast<size_t>(j)]);
            for (int j = 0; j < 7; ++j) std::fprintf(f, " %.6f", qs[static_cast<size_t>(i)][static_cast<size_t>(j)]);
            std::fprintf(f, "\n");
        }
        std::fclose(f);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: draft_probe <golden case>[,<case>...] [tokens] [out.txt]\n");
        return 2;
    }
    std::vector<std::string> names;
    for (std::string s = argv[1]; !s.empty();) {
        const size_t c = s.find(',');
        names.push_back(s.substr(0, c));
        s = c == std::string::npos ? std::string() : s.substr(c + 1);
    }
    const int want = argc > 2 ? std::atoi(argv[2]) : 96;
    engine::CoreOptions o;
    o.slots = 1, o.max_context = 4096, o.kv_gib = 0.5, o.verbose = false;
    o.test_hooks = std::getenv("DRAFT_LATTICE") != nullptr;
    std::string err;
    engine::Core::pin_launch_thread();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    Pool pool;
    for (const auto& n : names)
        if (const int r = run_case(core.get(), n, want, names.size() == 1 && argc > 3 ? argv[3] : nullptr, pool)) return r;
    if (names.size() > 1)
        std::printf("pooled over %zu cases: drafts kept per block %.3f of 7 (%d blocks); loop AL %.3f (%d rounds)\n",
                    names.size(), pool.blocks ? pool.kept / pool.blocks : 0.0, pool.blocks,
                    pool.rounds ? double(pool.emitted) / pool.rounds : 0.0, pool.rounds);
    return 0;
}
