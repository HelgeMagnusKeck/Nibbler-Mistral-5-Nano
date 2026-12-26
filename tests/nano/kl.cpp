// kl.cpp - nano_kl.exe: KL divergence of one engine configuration against a reference configuration on a fixed text
// set (prose, code, a thinking reply). Two runs of the program, one model in memory at a time:
//   nano_kl --dump ref.bin [config]     writes the log-probabilities (f32, every id) of every position
//   nano_kl --ref ref.bin [config]      reads them back and prints mean KL(ref || this) and top-1 agreement
// --ref may be given several times (each compared) and together with --dump (one load for both).
// config: [--models dir] [--trunk8] [--head8] [--trunk4 G] [--trunk4-file F] [--trunk4-skip B] [--kv8] [--mtp N] [--mtp-hot K] [--moe-sparse]
//         [--prompt-moe4] (the prompt rows' routed experts on two-term FP4 rows: not decode's bits) [--w2a4 0] (with
//         --moe-sparse --prompt-moe4: h f16 and w2 on f16 tiles instead of A4 rows, Forward::w2a4)
//         [--prompt-gdpc] the texts twice in one load: first with the GDP cores' scan (what the other options give; this is
//         what --dump writes), then with every chunk's GDP cores in chunks on tensor cores (forward.h prompt_gdpc, here
//         from 1 row on) against each --ref and against the --dump file just written
//         [--prompt-a8 1|2] (with --trunk8: the prompt rows' K8 linears on int8 rows) [--router8] (with --trunk8: the routers
//         as K8, and with --prompt-a8 2 the prompt's router and latent down on int8 rows) [--short8 0] (those two on bf16
//         rows all the same, Forward::short8)
//         [--prompt-t4x2] (with --trunk4: the prompt rows' NVFP4 linears on A4 rows, forward.h)
//         [--prompt-dsa8] (with --kv8: the prompt's attention in 8 bits)
//         [--ref-mx8] the release as Mistral serves it (PlanOptions::ref_mx8: the qscale'd linears and the experts' inputs
//         as MXFP8; give --kv8 too for its FP8 K|V) [--kplan-alt] every BF16 product summed in another order (the noise
//         floor: the same configuration against its own dump). Both are reference stages, never served (lever 59);
//         --ref-mx8 first checks its rounding against a host model of the rule (FAIL if a value differs).
// --long FILE (may be given several times): also the first --long-n (32768) tokens of that text file, read in the server's
// chunks of 8,192 rows, its last --long-k (512) positions compared: the attention's top-2048 selection far behind the
// short texts. A reference dumped with the same --long arguments holds them too.
// --timed N: afterwards N decode steps through the graph (one row), median wall time per step (the trunk's bytes show here)
// The positions are prompt rows (run() with every row's logits), which have decode steps' bits unless a prompt_* option
// (--prompt-moe4, --prompt-a8, --prompt-dsa8, ..) or --moe-sparse is given (its prompt w2 sums in tensor-core tiles, decode's in f32 chains: src/nano
// README "Prompt and decode rows with moe_sparse"). --mtp loads the MTP head and its cache (the trunk's logits do not
// change). Run it through tools\gpu.ps1 -TimeoutSec 600 (the load takes minutes).
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/kern/prod/mx8.h"
#include "src/nano/dims.h"
#include "src/nano/forward.h"
#include "src/nano/mx8ref.h"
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

// --long F: BOS and the file's tokens, cut to --long-n ids: the last --long-k + 1 rows' logits are compared
bool read_text(const std::string& path, std::string& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char b[65536];
    for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;)
        for (size_t i = 0; i < n; ++i)
            if (b[i] != '\r') out += b[i];
    std::fclose(f);
    return true;
}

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

// ---- --ref-mx8's rounding checked against a host model of the release's rule before the model loads
float pow2_up(float v) {   // smallest 2^e >= v > 0
    int e;
    const float f = std::frexp(v, &e);
    return std::ldexp(1.f, f == 0.5f ? e - 1 : e);
}
float e4m3_rn(float t) {   // |t| <= 448: E4M3 round to nearest even (std::nearbyint in the default rounding mode)
    const float a = std::fabs(t);
    float r;
    if (a < 0x1p-6f) r = std::nearbyint(a * 512.f) / 512.f;   // subnormal steps of 2^-9
    else {
        int e;
        (void)std::frexp(a, &e);                             // a in [2^(e-1), 2^e): 3 fraction bits
        const float step = std::ldexp(1.f, e - 4);
        r = std::nearbyint(a / step) * step;
    }
    return std::copysign(std::min(r, 448.f), t);
}
float mx8_host(float v, float amax) { return amax > 0 ? e4m3_rn(v / pow2_up(amax / 448.f)) * pow2_up(amax / 448.f) : 0.f; }
float bf_val(uint16_t u) { return std::bit_cast<float>(static_cast<uint32_t>(u) << 16); }
uint16_t bf_bits(float f) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16); }   // f exact in bf16
float h_val(uint16_t u) {
    const int e = (u >> 10) & 31, m = u & 1023;
    const float a = e ? std::ldexp(1.f + m / 1024.f, e - 15) : std::ldexp(static_cast<float>(m), -24);
    return u & 0x8000 ? -a : a;
}
uint16_t h_bits(float f) {   // f exact in f16, normal or 0
    if (f == 0) return std::signbit(f) ? 0x8000 : 0;
    const uint32_t b = std::bit_cast<uint32_t>(f);
    const int e = static_cast<int>((b >> 23) & 255) - 127 + 15;
    return static_cast<uint16_t>(((b >> 16) & 0x8000) | (e << 10) | ((b >> 13) & 1023));
}
// Rows of bf16 and f16 values (K = 768 and 12,288, groups of amax 2^-6 .. 2^7 with values down to 1/300 of it, zeros,
// an all-zero group) through mx8_rows, a bf16 matrix through kern::mx8_fake_weights; every value against the host.
bool mx8_check() {
    std::mt19937 rng(59);
    std::uniform_real_distribution<float> u(-1.f, 1.f), lg(-6.f, 7.f);
    long long checked = 0, bad = 0;
    for (const bool f16 : {false, true})
        for (const int K : {768, 12288}) {
            const int n = 5;
            std::vector<uint16_t> x(static_cast<size_t>(n) * K), y(x.size());
            for (size_t g = 0; g < x.size() / 32; ++g) {
                const float amax = std::exp2(std::floor(lg(rng))) * (1.f + 0.5f * std::fabs(u(rng)));
                for (int i = 0; i < 32; ++i) {
                    float v = g == 7 ? 0.f : amax * u(rng) * (i % 5 == 0 ? 1.f / 300.f : 1.f);
                    v = bf_val(bf_bits(v));   // a bf16 value (exact in f16 too, normal range kept below)
                    if (f16 && std::fabs(v) < 0x1p-14f) v = 0.f;
                    x[g * 32 + i] = f16 ? h_bits(v) : bf_bits(v);
                }
            }
            uint16_t* d = nullptr;
            if (cudaMalloc(&d, x.size() * 2) != cudaSuccess) return false;
            cudaMemcpy(d, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
            const cudaError_t e = nano::mx8_rows(f16, d, K, d, K, K, n, nullptr);
            cudaMemcpy(y.data(), d, y.size() * 2, cudaMemcpyDeviceToHost);
            cudaFree(d);
            if (e != cudaSuccess) return std::printf("FAIL mx8_rows: %s\n", cudaGetErrorString(e)), false;
            for (size_t g = 0; g < x.size() / 32; ++g) {
                float amax = 0;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(f16 ? h_val(x[g * 32 + i]) : bf_val(x[g * 32 + i])));
                for (int i = 0; i < 32; ++i) {
                    const float v = f16 ? h_val(x[g * 32 + i]) : bf_val(x[g * 32 + i]), want = mx8_host(v, amax);
                    const float got = f16 ? h_val(y[g * 32 + i]) : bf_val(y[g * 32 + i]);
                    ++checked, bad += got != want;
                }
            }
        }
    {   // weights: M x K bf16 in place
        const int M = 48, K = 3072;
        std::vector<uint16_t> w(static_cast<size_t>(M) * K), y(w.size());
        for (size_t g = 0; g < w.size() / 32; ++g) {
            const float amax = std::exp2(std::floor(lg(rng)) - 8.f);
            for (int i = 0; i < 32; ++i) w[g * 32 + i] = bf_bits(bf_val(bf_bits(amax * u(rng))));
        }
        uint16_t* d = nullptr;
        if (cudaMalloc(&d, w.size() * 2) != cudaSuccess) return false;
        cudaMemcpy(d, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
        const cudaError_t e = kern::mx8_fake_weights(d, M, K, nullptr);
        cudaMemcpy(y.data(), d, y.size() * 2, cudaMemcpyDeviceToHost);
        cudaFree(d);
        if (e != cudaSuccess) return std::printf("FAIL mx8_fake_weights: %s\n", cudaGetErrorString(e)), false;
        for (size_t g = 0; g < w.size() / 32; ++g) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(bf_val(w[g * 32 + i])));
            for (int i = 0; i < 32; ++i) ++checked, bad += bf_val(y[g * 32 + i]) != mx8_host(bf_val(w[g * 32 + i]), amax);
        }
    }
    std::printf("mx8 check: %lld values (bf16 and f16 rows, K 768 / 12288; bf16 weights) against the host rule, %lld differ\n", checked, bad);
    return bad == 0;
}

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
#else
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
#endif
    std::string dump_to;
    std::vector<std::string> ref_files;
    nano::PlanOptions po;
    bool kv8 = false, prompt_moe4 = false, prompt_gdpc = false, prompt_t4x2 = false, prompt_dsa8 = false, short8 = true;
    int prompt_a8 = 0;
    int mtp = 0, mtp_hot = 0, timed = 0, w2a4 = 1, long_n = 32768, long_k = 512;
    std::vector<std::string> longs;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--models") models = next();
        else if (a == "--dump") dump_to = next();
        else if (a == "--ref") ref_files.push_back(next());
        else if (a == "--ref-mx8") po.ref_mx8 = true;
        else if (a == "--kplan-alt") po.kplan_alt = true;
        else if (a == "--trunk8") po.trunk8 = true;
        else if (a == "--head8") po.head8 = true;
        else if (a == "--trunk4") po.trunk4 = static_cast<unsigned>(std::max(0, nano::parse_trunk4(next())));
        else if (a == "--trunk4-file") po.trunk4_file = next();
        else if (a == "--trunk4-skip") po.trunk4_skip = static_cast<uint64_t>(std::max(0LL, nano::parse_blocks(next())));
        else if (a == "--timed") timed = std::atoi(next().c_str());
        else if (a == "--kv8") kv8 = true;
        else if (a == "--moe-sparse") po.moe_sparse = true;
        else if (a == "--prompt-moe4") prompt_moe4 = true;
        else if (a == "--prompt-a8") prompt_a8 = std::atoi(next().c_str());
        else if (a == "--router8") po.router8 = true;
        else if (a == "--short8") short8 = std::atoi(next().c_str()) != 0;
        else if (a == "--prompt-gdpc") prompt_gdpc = true;
        else if (a == "--prompt-t4x2") prompt_t4x2 = true;
        else if (a == "--prompt-dsa8") prompt_dsa8 = true;
        else if (a == "--long") longs.push_back(next());
        else if (a == "--long-n") long_n = std::max(64, std::atoi(next().c_str()));
        else if (a == "--long-k") long_k = std::max(1, std::atoi(next().c_str()));
        else if (a == "--w2a4") w2a4 = std::atoi(next().c_str());
        else if (a == "--mtp") mtp = std::atoi(next().c_str());
        else if (a == "--mtp-hot") mtp_hot = std::atoi(next().c_str());
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    if (dump_to.empty() && ref_files.empty()) return std::printf("FAIL give --dump FILE (reference) and / or --ref FILE (compare)\n"), 1;

    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(models, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    std::vector<std::vector<int32_t>> ids;
    std::vector<std::string> names;
    int longest = 0;
    for (const Text& t : kTexts) {
        ids.emplace_back();
        tok.encode_with_special(t.text, ids.back());
        names.push_back(t.name);
        longest = std::max(longest, static_cast<int>(ids.back().size()));
    }
    const size_t shorts = ids.size();
    for (const std::string& path : longs) {
        std::string t;
        if (!read_text(path, t)) return std::printf("FAIL cannot read %s\n", path.c_str()), 1;
        ids.emplace_back(1, tok.special_id("<s>"));
        tok.encode(t, ids.back());
        if (static_cast<int>(ids.back().size()) < long_n)
            return std::printf("FAIL %s has %zu tokens, --long-n %d\n", path.c_str(), ids.back().size(), long_n), 1;
        ids.back().resize(static_cast<size_t>(long_n));
        const size_t cut = path.find_last_of("/\\");
        names.push_back("long " + path.substr(cut == std::string::npos ? 0 : cut + 1));
        longest = std::max(longest, long_n);
    }

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    if (po.ref_mx8 && !mx8_check()) return std::printf("FAIL the MXFP8 rounding of --ref-mx8\n"), 1;
    po.mtp = mtp > 0;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    constexpr int kChunk = 512;
    nano::ForwardOptions fo;
    fo.max_chunk = longs.empty() ? kChunk : 8192;   // the long texts in the server's chunks
    fo.max_logit_rows = longs.empty() ? kChunk : std::max(kChunk, long_k + 1);
    fo.max_context = std::max(nano::kTopK, longest + 8);
    fo.mtp = mtp;
    fo.mtp_hot = mtp_hot;
    fo.kv8 = kv8;
    fo.moe_sparse = po.moe_sparse;
    fo.prompt_moe4 = prompt_moe4;
    fo.prompt_gdpc = prompt_gdpc;
    fo.prompt_dsa8 = prompt_dsa8;
    fo.prompt_a8 = po.trunk8 ? prompt_a8 : 0;
    fo.prompt_t4x2 = po.trunk4 != 0 && prompt_t4x2;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    auto w = nano::load(std::move(*plan), **arena, stream->get());
    if (!w) return std::printf("FAIL load: %s\n", w.error().message.c_str()), 1;
    auto f = nano::Forward::create(**w, **arena, fo, stream->get());
    if (!f) return std::printf("FAIL %s\n", f.error().message.c_str()), 1;
    (*f)->w2a4 = w2a4 != 0;
    (*f)->short8 = short8;
    std::printf("config: trunk8 %d, head8 %d, trunk4 %s%s, skip %s, kv8 %d, mtp %d, moe_sparse %d, prompt_moe4 %d, router8 %d, short8 %d, w2a4 %d%s%s, prompt_a8 %d, prompt_t4x2 %d, prompt_gdpc %d, prompt_dsa8 %d; GPU arena %.2f GiB\n",
                po.trunk8, po.head8, po.trunk4 ? nano::trunk4_text(po.trunk4).c_str() : "-", po.trunk4_file.empty() ? "" : " (calibrated file)",
                nano::blocks_text(po.trunk4_skip).c_str(), kv8, mtp, po.moe_sparse, prompt_moe4, po.router8, short8, w2a4, po.ref_mx8 ? ", ref_mx8" : "",
                po.kplan_alt ? ", kplan_alt" : "", fo.prompt_a8, fo.prompt_t4x2, prompt_gdpc, prompt_dsa8, (*arena)->device_used() / 1073741824.0);

    // one pass over the texts: writes `dump` (when named), compares with each of `refs`
    const auto measure = [&](const std::string& dump, const std::vector<std::string>& refs) -> int {
        std::FILE* out = nullptr;
        if (!dump.empty() && !(out = std::fopen(dump.c_str(), "wb"))) return std::printf("FAIL cannot open %s\n", dump.c_str()), 1;
        std::vector<std::FILE*> ins;
        for (const std::string& r : refs) {
            ins.push_back(std::fopen(r.c_str(), "rb"));
            if (!ins.back()) return std::printf("FAIL cannot open %s\n", r.c_str()), 1;
        }
        const size_t V = nano::kVocab, R = refs.size();
        std::vector<float> rows(static_cast<size_t>(fo.max_logit_rows) * V), row(V), rrow(V);
        // per reference: KL(ref || this), its largest, KL(this || ref), top-1 agreement; per text and over all texts
        struct Acc {
            double kl = 0, klmax = 0, rev = 0;
            long long n = 0, top = 0;
        };
        std::vector<Acc> all(R);
        bool ok = true;
        for (size_t t = 0; t < ids.size() && ok; ++t) {
            const auto& seq = ids[t];
            if (auto r = (*f)->reset(0); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
            std::vector<Acc> acc(R);
            long long n = 0;
            // every position but the last predicts the next id
            // (a long text: only the last long_k of them, read by one run() after the rest of the text)
            const bool lng = t >= shorts;
            const size_t from = lng ? seq.size() - std::min(seq.size(), static_cast<size_t>(long_k) + 1) : 0;
            if (lng && from > 0) {
                const auto t1 = std::chrono::steady_clock::now();
                if (auto r = (*f)->run(0, std::span<const int32_t>(seq.data(), from), 1); !r)
                    return std::printf("FAIL run: %s\n", r.error().message.c_str()), 1;
                (void)cudaStreamSynchronize(stream->get());
                std::printf("%s: the first %zu tokens read in %.2f s\n", names[t].c_str(), from, std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
            }
            const size_t step = lng ? seq.size() - from : static_cast<size_t>(kChunk);
            for (size_t p0 = from; p0 < seq.size() && ok; p0 += step) {
                const int m = static_cast<int>(std::min<size_t>(step, seq.size() - p0));
                if (auto r = (*f)->run(0, std::span<const int32_t>(seq.data() + p0, static_cast<size_t>(m)), m); !r)
                    return std::printf("FAIL run: %s\n", r.error().message.c_str()), 1;
                if (cudaMemcpy(rows.data(), (*f)->logits(), static_cast<size_t>(m) * V * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
                    return std::printf("FAIL logits copy\n"), 1;
                for (int i = 0; i < m && p0 + static_cast<size_t>(i) + 1 < seq.size() && ok; ++i) {
                    std::copy_n(rows.data() + static_cast<size_t>(i) * V, V, row.data());
                    log_softmax(row);
                    ++n;
                    if (out) std::fwrite(row.data(), 4, V, out);
                    const int top = argmax(row);
                    for (size_t j = 0; j < R; ++j) {
                        if (std::fread(rrow.data(), 4, V, ins[j]) != V) {
                            std::printf("FAIL %s ends early (another text set?)\n", refs[j].c_str());
                            ok = false;
                            break;
                        }
                        double d = 0, e = 0;
                        for (size_t v = 0; v < V; ++v) {
                            const double lp = rrow[v], lq = row[v];
                            if (lp > -40) d += std::exp(lp) * (lp - lq);
                            if (lq > -40) e += std::exp(lq) * (lq - lp);
                        }
                        Acc& a = acc[j];
                        a.kl += d, a.klmax = std::max(a.klmax, d), a.rev += e, a.top += argmax(rrow) == top, ++a.n;
                    }
                }
            }
            if (!ok) break;
            if (out) std::printf("%-9s %5zu tokens, %lld positions written to %s\n", names[t].c_str(), seq.size(), n, dump.c_str());
            for (size_t j = 0; j < R; ++j) {
                const Acc& a = acc[j];
                const double k = static_cast<double>(std::max(1LL, a.n));
                std::printf("%-9s %5zu tokens: mean KL %.5f (largest %.4f), reverse %.5f, top-1 agreement %.2f %%%s%s\n", names[t].c_str(), seq.size(),
                            a.kl / k, a.klmax, a.rev / k, 100.0 * a.top / k, R > 1 ? "  ref " : "", R > 1 ? refs[j].c_str() : "");
                all[j].kl += a.kl, all[j].klmax = std::max(all[j].klmax, a.klmax), all[j].rev += a.rev, all[j].n += a.n, all[j].top += a.top;
            }
            std::fflush(stdout);
        }
        if (out) std::fclose(out);
        for (std::FILE* x : ins) std::fclose(x);
        if (!ok) return 1;
        for (size_t j = 0; j < R; ++j) {
            const double k = static_cast<double>(std::max(1LL, all[j].n));
            std::printf("all       %lld positions: mean KL %.5f (largest %.4f), reverse %.5f, top-1 agreement %.2f %%  ref %s\n", all[j].n,
                        all[j].kl / k, all[j].klmax, all[j].rev / k, 100.0 * all[j].top / k, refs[j].c_str());
        }
        return 0;
    };
    (*f)->gdpc_rows = 0;
    if (const int e = measure(dump_to, ref_files); e != 0) return e;
    if (prompt_gdpc) {
        std::printf("the same with the GDP cores in chunks (prompt_gdpc):\n");
        (*f)->gdpc_rows = 1;
        std::vector<std::string> r2 = ref_files;
        if (!dump_to.empty()) r2.push_back(dump_to);
        if (const int e = measure("", r2); e != 0) return e;
    }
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
