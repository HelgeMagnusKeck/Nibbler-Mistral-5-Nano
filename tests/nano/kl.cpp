// kl.cpp - nano_kl.exe: KL divergence of one engine configuration against a reference configuration on a fixed text
// set (prose, code, a thinking reply). Two runs of the program, one model in memory at a time:
//   nano_kl --dump ref.bin [config]     writes the log-probabilities (f32, every id) of every position
//   nano_kl --ref ref.bin [config]      reads them back and prints mean KL(ref || this) and top-1 agreement
// config: [--models dir] [--trunk8] [--head8] [--trunk4 G] [--trunk4-file F] [--trunk4-skip B] [--kv8] [--mtp N] [--mtp-hot K] [--moe-sparse]
//         [--prompt-moe4] (the prompt rows' routed experts on two-term FP4 rows: not decode's bits) [--w2a4 0] (with
//         --moe-sparse --prompt-moe4: h f16 and w2 on f16 tiles instead of A4 rows, Forward::w2a4)
// --timed N: afterwards N decode steps through the graph (one row), median wall time per step (the trunk's bytes show here)
// The positions are prompt rows (run() with every row's logits), which have decode steps' bits unless a prompt_* option
// is given (--prompt-moe4). --mtp loads the MTP head and its cache (the trunk's logits do not change). Run it through
// tools\gpu.ps1 -TimeoutSec 600 (the load takes minutes).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/dims.h"
#include "src/nano/forward.h"
#include "src/nano/weights.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;

constexpr const char* kProse =
    "<s>The harbour town woke slowly that winter. Fishing boats sat in rows along the stone quay, their nets folded and "
    "stiff with frost, and the gulls walked rather than flew, as if the cold had taken the trouble out of them. Marta "
    "opened the bakery at six, as her mother had done for thirty years, and the first customers were always the same: "
    "the harbour master with his grey scarf, two dock workers who never spoke before their coffee, and a schoolteacher "
    "who bought one roll and read the paper standing up by the window.\n\n"
    "It was the schoolteacher who noticed the ship first. It came in without lights, low in the water, a cargo vessel of "
    "a kind nobody in the town had seen in years. The harbour master put down his cup, looked at it for a long moment, "
    "and went out without his scarf. By noon the whole town knew that the ship carried no crew that anyone could find, "
    "only a cargo of sealed wooden crates, each stamped with the name of a company that had closed before the war.\n\n"
    "Questions spread faster than answers. Some said the ship had drifted for decades, caught in the currents of the "
    "northern sea; others that it had been sent on purpose, by someone who wanted the crates found here and nowhere "
    "else. Marta listened to all of it while she worked, and said little. She had seen the name on the crates before, "
    "on a letter her grandfather kept in a drawer of the old desk upstairs, a letter nobody had ever been allowed to read.";

constexpr const char* kCode =
    "<s>// ring_buffer.h - a fixed-capacity single-producer single-consumer queue for audio frames.\n"
    "#pragma once\n\n#include <atomic>\n#include <cstddef>\n#include <cstring>\n#include <memory>\n\n"
    "template <typename T>\nclass RingBuffer {\npublic:\n"
    "    explicit RingBuffer(size_t capacity) : cap_(round_up(capacity)), mask_(cap_ - 1), data_(new T[cap_]) {}\n\n"
    "    // Copies up to n items in; returns how many fit. Called by the producer thread only.\n"
    "    size_t push(const T* items, size_t n) {\n"
    "        const size_t head = head_.load(std::memory_order_relaxed);\n"
    "        const size_t tail = tail_.load(std::memory_order_acquire);\n"
    "        const size_t room = cap_ - (head - tail);\n"
    "        n = n < room ? n : room;\n"
    "        const size_t first = std::min(n, cap_ - (head & mask_));\n"
    "        std::memcpy(data_.get() + (head & mask_), items, first * sizeof(T));\n"
    "        std::memcpy(data_.get(), items + first, (n - first) * sizeof(T));\n"
    "        head_.store(head + n, std::memory_order_release);\n"
    "        return n;\n    }\n\n"
    "    // Copies up to n items out; returns how many were there. Called by the consumer thread only.\n"
    "    size_t pop(T* out, size_t n) {\n"
    "        const size_t tail = tail_.load(std::memory_order_relaxed);\n"
    "        const size_t head = head_.load(std::memory_order_acquire);\n"
    "        const size_t avail = head - tail;\n"
    "        n = n < avail ? n : avail;\n"
    "        const size_t first = std::min(n, cap_ - (tail & mask_));\n"
    "        std::memcpy(out, data_.get() + (tail & mask_), first * sizeof(T));\n"
    "        std::memcpy(out + first, data_.get(), (n - first) * sizeof(T));\n"
    "        tail_.store(tail + n, std::memory_order_release);\n"
    "        return n;\n    }\n\n"
    "    size_t size() const {\n"
    "        return head_.load(std::memory_order_acquire) - tail_.load(std::memory_order_acquire);\n    }\n"
    "    size_t capacity() const { return cap_; }\n\n"
    "private:\n"
    "    static size_t round_up(size_t v) {\n"
    "        size_t p = 1;\n        while (p < v) p <<= 1;\n        return p;\n    }\n\n"
    "    const size_t cap_, mask_;\n    std::unique_ptr<T[]> data_;\n"
    "    alignas(64) std::atomic<size_t> head_{0};\n    alignas(64) std::atomic<size_t> tail_{0};\n};\n\n"
    "// Example: the audio callback pushes 480 frames every 10 ms, the encoder thread pops them in blocks of 960.\n"
    "inline void example() {\n"
    "    RingBuffer<float> rb(4096);\n    std::vector<float> in(480, 0.5f), out(960);\n"
    "    for (int i = 0; i < 4; ++i) rb.push(in.data(), in.size());\n"
    "    while (rb.size() >= out.size()) {\n        const size_t got = rb.pop(out.data(), out.size());\n"
    "        (void)got;\n    }\n}\n";

constexpr const char* kThinking =
    "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]A train leaves at 9:40 and travels 210 km "
    "at an average of 84 km/h. A second train leaves the same station 25 minutes later on the same line and arrives at "
    "the same time. What was the second train's average speed? Explain briefly.[/INST][THINK]Let me work out the first "
    "train's travel time. 210 km at 84 km/h is 210 / 84 hours. 84 times 2 is 168, and 210 minus 168 is 42, which is half "
    "of 84, so the time is 2.5 hours, that is 2 hours 30 minutes. It leaves at 9:40, so it arrives at 12:10.\n\n"
    "The second train leaves 25 minutes later, at 10:05, and arrives at the same time, 12:10. So its travel time is 2 "
    "hours 5 minutes. In hours that is 2 + 5/60 = 2 + 1/12 = 25/12 hours.\n\n"
    "Its average speed is the distance over the time: 210 / (25/12) = 210 * 12 / 25 = 2520 / 25 = 100.8 km/h.\n\n"
    "Let me check: 100.8 km/h for 25/12 hours gives 100.8 * 25 / 12 = 2520 / 12 = 210 km. Correct. So the answer is "
    "100.8 km/h. I should present the steps clearly: the first train's time, the arrival time, the second train's time, "
    "then the speed.[/THINK]**First train:** 210 km / 84 km/h = 2.5 h, so it arrives at 9:40 + 2:30 = **12:10**.\n\n"
    "**Second train:** it leaves at 10:05 and also arrives at 12:10, so it travels for 2 h 5 min = 25/12 h.\n\n"
    "**Speed:** 210 km / (25/12 h) = 210 x 12 / 25 = **100.8 km/h**.\n\n"
    "Check: 100.8 km/h x 25/12 h = 210 km.</s>";

struct Text {
    const char* name;
    const char* text;
};
constexpr Text kTexts[] = {{"prose", kProse}, {"code", kCode}, {"thinking", kThinking}};

// log-softmax of a row, in place, as f64 sums
void log_softmax(std::vector<float>& v) {
    float mx = -INFINITY;
    for (float x : v) mx = std::max(mx, x);
    double s = 0;
    for (float x : v) s += std::exp(static_cast<double>(x - mx));
    const float lse = mx + static_cast<float>(std::log(s));
    for (float& x : v) x -= lse;
}

int argmax(const std::vector<float>& v) { return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin()); }

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
#else
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
#endif
    std::string dump, ref;
    nano::PlanOptions po;
    bool kv8 = false, prompt_moe4 = false;
    int mtp = 0, mtp_hot = 0, timed = 0, w2a4 = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--models") models = next();
        else if (a == "--dump") dump = next();
        else if (a == "--ref") ref = next();
        else if (a == "--trunk8") po.trunk8 = true;
        else if (a == "--head8") po.head8 = true;
        else if (a == "--trunk4") po.trunk4 = static_cast<unsigned>(std::max(0, nano::parse_trunk4(next())));
        else if (a == "--trunk4-file") po.trunk4_file = next();
        else if (a == "--trunk4-skip") po.trunk4_skip = static_cast<uint64_t>(std::max(0LL, nano::parse_blocks(next())));
        else if (a == "--timed") timed = std::atoi(next().c_str());
        else if (a == "--kv8") kv8 = true;
        else if (a == "--moe-sparse") po.moe_sparse = true;
        else if (a == "--prompt-moe4") prompt_moe4 = true;
        else if (a == "--w2a4") w2a4 = std::atoi(next().c_str());
        else if (a == "--mtp") mtp = std::atoi(next().c_str());
        else if (a == "--mtp-hot") mtp_hot = std::atoi(next().c_str());
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    if (dump.empty() == ref.empty()) return std::printf("FAIL give --dump FILE (reference) or --ref FILE (compare)\n"), 1;

    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(models, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    std::vector<std::vector<int32_t>> ids;
    int longest = 0;
    for (const Text& t : kTexts) {
        ids.emplace_back();
        tok.encode_with_special(t.text, ids.back());
        longest = std::max(longest, static_cast<int>(ids.back().size()));
    }

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    po.mtp = mtp > 0;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    constexpr int kChunk = 512;
    nano::ForwardOptions fo;
    fo.max_chunk = kChunk;
    fo.max_logit_rows = kChunk;
    fo.max_context = std::max(nano::kTopK, longest + 8);
    fo.mtp = mtp;
    fo.mtp_hot = mtp_hot;
    fo.kv8 = kv8;
    fo.moe_sparse = po.moe_sparse;
    fo.prompt_moe4 = prompt_moe4;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    auto w = nano::load(std::move(*plan), **arena, stream->get());
    if (!w) return std::printf("FAIL load: %s\n", w.error().message.c_str()), 1;
    auto f = nano::Forward::create(**w, **arena, fo, stream->get());
    if (!f) return std::printf("FAIL %s\n", f.error().message.c_str()), 1;
    (*f)->w2a4 = w2a4 != 0;
    std::printf("config: trunk8 %d, head8 %d, trunk4 %s%s, skip %s, kv8 %d, mtp %d, moe_sparse %d, prompt_moe4 %d, w2a4 %d; GPU arena %.2f GiB\n", po.trunk8, po.head8,
                po.trunk4 ? nano::trunk4_text(po.trunk4).c_str() : "-", po.trunk4_file.empty() ? "" : " (calibrated file)",
                nano::blocks_text(po.trunk4_skip).c_str(), kv8, mtp, po.moe_sparse, prompt_moe4, w2a4,
                (*arena)->device_used() / 1073741824.0);

    std::FILE* io = std::fopen(dump.empty() ? ref.c_str() : dump.c_str(), dump.empty() ? "rb" : "wb");
    if (!io) return std::printf("FAIL cannot open %s\n", dump.empty() ? ref.c_str() : dump.c_str()), 1;
    const size_t V = nano::kVocab;
    std::vector<float> rows(kChunk * V), row(V), rrow(V);
    double kl_all = 0;
    long long n_all = 0, top_all = 0;
    bool ok = true;
    for (size_t t = 0; t < ids.size() && ok; ++t) {
        const auto& seq = ids[t];
        if (auto r = (*f)->reset(0); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
        double kl = 0, klmax = 0;
        long long n = 0, top = 0;
        // every position but the last predicts the next id
        for (size_t p0 = 0; p0 < seq.size(); p0 += kChunk) {
            const int m = static_cast<int>(std::min<size_t>(kChunk, seq.size() - p0));
            if (auto r = (*f)->run(0, std::span<const int32_t>(seq.data() + p0, static_cast<size_t>(m)), m); !r)
                return std::printf("FAIL run: %s\n", r.error().message.c_str()), 1;
            if (cudaMemcpy(rows.data(), (*f)->logits(), static_cast<size_t>(m) * V * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                return std::printf("FAIL logits copy\n"), 1;
            for (int i = 0; i < m && p0 + static_cast<size_t>(i) + 1 < seq.size(); ++i) {
                std::copy_n(rows.data() + static_cast<size_t>(i) * V, V, row.data());
                log_softmax(row);
                if (!dump.empty()) {
                    std::fwrite(row.data(), 4, V, io);
                    ++n;
                    continue;
                }
                if (std::fread(rrow.data(), 4, V, io) != V) {
                    std::printf("FAIL %s ends early (another text set?)\n", ref.c_str());
                    ok = false;
                    break;
                }
                double d = 0;
                for (size_t v = 0; v < V; ++v) {
                    const double lp = rrow[v];
                    if (lp > -40) d += std::exp(lp) * (lp - row[v]);
                }
                kl += d, klmax = std::max(klmax, d);
                top += argmax(rrow) == argmax(row);
                ++n;
            }
            if (!ok) break;
        }
        if (!dump.empty()) std::printf("%-9s %5zu tokens, %lld positions written\n", kTexts[t].name, seq.size(), n);
        else std::printf("%-9s %5zu tokens: mean KL %.5f (largest %.4f), top-1 agreement %.2f %%\n", kTexts[t].name, seq.size(),
                         kl / std::max(1LL, n), klmax, 100.0 * top / std::max(1LL, n));
        kl_all += kl, n_all += n, top_all += top;
        std::fflush(stdout);
    }
    std::fclose(io);
    if (!ok) return 1;
    if (dump.empty()) std::printf("all       %lld positions: mean KL %.5f, top-1 agreement %.2f %%\n", n_all, kl_all / std::max(1LL, n_all),
                                  100.0 * top_all / std::max(1LL, n_all));
    if (timed > 0) {   // decode steps after the code text's first 64 ids, fed the text's next ids
        using clk = std::chrono::steady_clock;
        const auto& seq = ids[1];
        (*f)->graphs = true;
        if (auto r = (*f)->reset(0); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
        if (auto r = (*f)->run(0, std::span<const int32_t>(seq.data(), 64), 1); !r) return std::printf("FAIL run: %s\n", r.error().message.c_str()), 1;
        std::vector<double> ms;
        for (int i = 0; i < timed; ++i) {
            const int32_t id = seq[64 + static_cast<size_t>(i) % (seq.size() - 64)];
            const auto t1 = clk::now();
            if (auto r = (*f)->run(0, std::span<const int32_t>(&id, 1), 1); !r) return std::printf("FAIL step: %s\n", r.error().message.c_str()), 1;
            cudaStreamSynchronize(stream->get());
            ms.push_back(std::chrono::duration<double, std::milli>(clk::now() - t1).count());
        }
        std::sort(ms.begin(), ms.end());
        std::printf("decode step (graph, 1 row, head %s): median %.2f ms, min %.2f (%d steps)\n", po.head8 ? "K8" : "BF16", ms[ms.size() / 2],
                    ms.front(), timed);
    }
    std::printf("PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
