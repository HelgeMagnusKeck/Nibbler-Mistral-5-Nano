// hess.cpp - nano_hess: the statistics of the trunk4 calibration. Reads token-id documents (tools/w4cal/nano_corpus.py)
// through the BF16 model's prompt chunks and sums, per input of a block linear (forward.h Probe::input: GDP fused input
// and wo, DSA fused input and wo, dense w1 / w2, shared w1 / w2, latent down / up of every block; not the MTP head),
// H = X^T X in f32 on the GPU (hess.cu). Writes per set <out>/L<layer>_<what>.f32 (K x K f32, the 128-tiles on and
// above the diagonal, the lower ones 0) and <out>/hess.json (file, layer, what, K, rows): tools/w4cal's format.
// Checks the kernel against a host sum first. Loads the model: run through tools\gpu.ps1.
//
//   nano_hess --set <ids> <out dir> [--set <ids> <out dir> ..] [--models dir] [--chunk 4096] [--seq 4096] [--tokens N]
//             [--blocks N]
//
// ids: int32 little-endian token ids, documents separated by -1 (each starting with its BOS). A document is read in
// pieces of at most --seq tokens, each from a fresh slot (pieces under 16 tokens are skipped); --tokens: at most that
// many per set; --blocks N: blocks 0..N-1 only (a quick check). The Hessians are zeroed between sets.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/dims.h"
#include "src/nano/forward.h"
#include "src/nano/weights.h"
#include "tests/nano/hess.h"

namespace {

using namespace fp4;
using Clock = std::chrono::steady_clock;
double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Hess {
    int kind = 0, layer = 0, K = 0;
    float* H = nullptr;          // packed upper tiles (device)
    unsigned long long rows = 0;
};

std::vector<std::vector<int32_t>> read_docs(const std::string& path) {
    std::vector<std::vector<int32_t>> docs;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return docs;
    std::vector<int32_t> all;
    int32_t buf[65536];
    for (size_t n; (n = std::fread(buf, 4, 65536, f)) > 0;) all.insert(all.end(), buf, buf + n);
    std::fclose(f);
    docs.emplace_back();
    for (int32_t v : all) {
        if (v < 0) {
            if (!docs.back().empty()) docs.emplace_back();
        } else {
            docs.back().push_back(v);
        }
    }
    if (docs.back().empty()) docs.pop_back();
    return docs;
}

uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
float bf16_value(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// The kernel against a host X^T X: K 384, 77 rows (a partial step of 32), row stride 400.
bool check_kernel(cudaStream_t s) {
    const int K = 384, n = 77, ld = 400;
    std::vector<uint16_t> x(static_cast<size_t>(n) * ld);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = bf16_bits(nd(rng));
    const size_t P = nano::test::hess_packed_floats(K);
    uint16_t* xd = nullptr;
    float* hd = nullptr;
    if (cudaMalloc(&xd, x.size() * 2) != cudaSuccess || cudaMalloc(&hd, P * 4) != cudaSuccess) return false;
    cudaMemcpy(xd, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(hd, 0, P * 4);
    bool ok = nano::test::hess_accum(xd, ld, K, n, hd, s) == cudaSuccess && nano::test::hess_accum(xd, ld, K, n, hd, s) == cudaSuccess;   // twice: it adds
    cudaStreamSynchronize(s);
    std::vector<float> packed(P), full(static_cast<size_t>(K) * K);
    cudaMemcpy(packed.data(), hd, P * 4, cudaMemcpyDeviceToHost);
    cudaFree(xd);
    cudaFree(hd);
    nano::test::hess_unpack(packed.data(), K, full.data());
    double num = 0, den = 0, lower = 0;
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j) {
            const double got = full[static_cast<size_t>(i) * K + j];
            if (j / 128 < i / 128) {
                lower += std::fabs(got);
                continue;
            }
            double ref = 0;
            for (int r = 0; r < n; ++r) ref += static_cast<double>(bf16_value(x[static_cast<size_t>(r) * ld + i])) * bf16_value(x[static_cast<size_t>(r) * ld + j]);
            ref *= 2;
            num += (got - ref) * (got - ref), den += ref * ref;
        }
    const double rel = std::sqrt(num / den);
    ok = ok && rel < 1e-6 && lower == 0;
    std::printf("%s Hessian kernel against a host sum (K %d, %d rows, added twice): relative L2 %.2e, lower tiles %s\n", ok ? "ok  " : "FAIL", K, n,
                rel, lower == 0 ? "zero" : "NOT zero");
    return ok;
}

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
#else   // the same folders as WSL sees them
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
#endif
    std::vector<std::pair<std::string, std::string>> sets;
    int chunk = 4096, seq = 4096, blocks = 40;
    long long max_tokens = 1ll << 40;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--set" && i + 2 < argc) sets.emplace_back(argv[i + 1], argv[i + 2]), i += 2;
        else if (a == "--models" && i + 1 < argc) models = argv[++i];
        else if (a == "--chunk" && i + 1 < argc) chunk = std::atoi(argv[++i]);
        else if (a == "--seq" && i + 1 < argc) seq = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) max_tokens = std::atoll(argv[++i]);
        else if (a == "--blocks" && i + 1 < argc) blocks = std::atoi(argv[++i]);
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    if (sets.empty() || chunk < 16 || seq < 16) return std::printf("usage: nano_hess --set <ids> <out dir> [..] [--models dir] [--chunk N] [--seq N] [--tokens N] [--blocks N]\n"), 2;

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    cudaStream_t s = stream->get();
    if (!check_kernel(s)) return 1;

    nano::PlanOptions po;   // the BF16 trunk as shipped: the calibration's source
    po.end_block = blocks;
    po.head = 0;            // no head: the statistics stop at the last block
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fo;
    fo.max_chunk = chunk;
    fo.max_context = std::max(seq, 2048);
    fo.max_logit_rows = 1;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto wr = nano::load(std::move(*plan), **arena, s);
    if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
    const nano::Weights& W = **wr;
    auto fr = nano::Forward::create(W, **arena, fo, s);
    if (!fr) return std::printf("FAIL %s\n", fr.error().message.c_str()), 1;
    nano::Forward& F = **fr;
    std::printf("loaded blocks 0..%d (BF16 trunk, no head) in %.1f s; GPU arena %.2f GiB (forward chunk %d, context %d)\n", W.end_block() - 1,
                W.stats.total_s, (*arena)->device_used() / 1073741824.0, chunk, fo.max_context);

    // One Hessian per (kind, tensor layer) of the loaded blocks.
    std::vector<Hess> hs;
    for (int bi = 0; bi < W.end_block(); ++bi) {
        const nano::Block& b = W.config.blocks[static_cast<size_t>(bi)];
        if (b.kind == nano::Mixer::gdp) hs.push_back({nano::kInGdp, b.mixer, nano::kDim}), hs.push_back({nano::kInGdpWo, b.mixer, nano::kGdpGate});
        else hs.push_back({nano::kInDsa, b.mixer, nano::kDim}), hs.push_back({nano::kInDsaWo, b.mixer, nano::kHeads * nano::kHeadDim});
        if (b.ffn == nano::Ffn::dense)
            hs.push_back({nano::kInDenseW1, b.ffn_tensors, nano::kDim}), hs.push_back({nano::kInDenseW2, b.ffn_tensors, nano::kDenseHidden});
        if (b.ffn == nano::Ffn::moe) {
            hs.push_back({nano::kInShW1, b.ffn_tensors, nano::kDim});
            hs.push_back({nano::kInShW2, b.ffn_tensors, nano::kExpertHidden});
            hs.push_back({nano::kInLatDown, b.ffn_tensors, nano::kDim});
            hs.push_back({nano::kInLatUp, b.ffn_tensors, nano::kLatent});
        }
    }
    std::map<std::pair<int, int>, size_t> at;
    size_t total = 0;
    for (size_t i = 0; i < hs.size(); ++i) {
        at[{hs[i].kind, hs[i].layer}] = i;
        const size_t bytes = nano::test::hess_packed_floats(hs[i].K) * 4;
        if (cudaMalloc(&hs[i].H, bytes) != cudaSuccess) return std::printf("FAIL no GPU memory for Hessian %zu (%.2f GB so far)\n", i, total / 1e9), 1;
        total += bytes;
    }
    std::printf("%zu input Hessians, %.2f GB on the GPU (upper tiles)\n", hs.size(), total / 1e9);
    int unknown = 0;
    F.probe.input = [&](int kind, int layer, int n, const uint16_t* x, int ld, int K) {
        const auto it = at.find({kind, layer});
        if (it == at.end() || hs[it->second].K != K) {
            ++unknown;
            return;
        }
        Hess& h = hs[it->second];
        if (nano::test::hess_accum(x, ld, K, n, h.H, s) != cudaSuccess) ++unknown;
        h.rows += static_cast<unsigned long long>(n);
    };

    for (const auto& [ids_path, out_dir] : sets) {
        const auto docs = read_docs(ids_path);
        if (docs.empty()) return std::printf("FAIL cannot read token ids from %s\n", ids_path.c_str()), 1;
        for (Hess& h : hs) {
            cudaMemsetAsync(h.H, 0, nano::test::hess_packed_floats(h.K) * 4, s);
            h.rows = 0;
        }
        const auto t0 = Clock::now();
        long long tokens = 0, pieces = 0;
        size_t nd = 0;
        for (const auto& d : docs) {
            if (tokens >= max_tokens) break;
            ++nd;
            for (size_t p = 0; p < d.size() && tokens < max_tokens; p += static_cast<size_t>(seq)) {
                const size_t n = std::min({d.size() - p, static_cast<size_t>(seq), static_cast<size_t>(max_tokens - tokens)});
                if (n < 16) break;
                if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), 1;
                if (auto r = F.run(std::span<const int32_t>(d.data() + p, n), 1); !r)
                    return std::printf("FAIL document %zu: %s\n", nd - 1, r.error().message.c_str()), 1;
                tokens += static_cast<long long>(n), ++pieces;
            }
        }
        if (cudaStreamSynchronize(s) != cudaSuccess) return std::printf("FAIL stream\n"), 1;
        if (unknown) return std::printf("FAIL %d inputs without a Hessian or a failed launch\n", unknown), 1;
        const double tr = secs(t0);
        std::printf("set %s: %zu documents, %lld pieces, %lld tokens in %.1f s (%.0f tokens/s, Hessians included)\n", ids_path.c_str(), nd, pieces,
                    tokens, tr, tokens / tr);
        const auto t1 = Clock::now();
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        std::string js = "[\n";
        std::vector<float> packed, full;
        double bytes = 0;
        for (size_t i = 0; i < hs.size(); ++i) {
            const Hess& h = hs[i];
            packed.resize(nano::test::hess_packed_floats(h.K));
            full.resize(static_cast<size_t>(h.K) * h.K);
            if (cudaMemcpy(packed.data(), h.H, packed.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return std::printf("FAIL copy of H\n"), 1;
            nano::test::hess_unpack(packed.data(), h.K, full.data());
            const std::string name = std::format("L{:02}_{}.f32", h.layer, nano::kInNames[h.kind]);
            std::FILE* f = std::fopen((std::filesystem::path(out_dir) / name).string().c_str(), "wb");
            if (!f || std::fwrite(full.data(), 4, full.size(), f) != full.size()) {
                if (f) std::fclose(f);
                return std::printf("FAIL cannot write %s\n", name.c_str()), 1;
            }
            std::fclose(f);
            bytes += full.size() * 4.0;
            js += std::format("  {{\"file\": \"{}\", \"layer\": {}, \"what\": \"{}\", \"K\": {}, \"rows\": {}}}{}\n", name, h.layer,
                              nano::kInNames[h.kind], h.K, h.rows, i + 1 < hs.size() ? "," : "");
        }
        js += "]\n";
        std::FILE* f = std::fopen((std::filesystem::path(out_dir) / "hess.json").string().c_str(), "wb");
        if (!f) return std::printf("FAIL cannot write hess.json\n"), 1;
        std::fwrite(js.data(), 1, js.size(), f);
        std::fclose(f);
        std::printf("wrote %zu Hessians (%.2f GB) and hess.json to %s in %.1f s\n", hs.size(), bytes / 1e9, out_dir.c_str(), secs(t1));
    }
    for (Hess& h : hs) cudaFree(h.H);
    std::printf("PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
