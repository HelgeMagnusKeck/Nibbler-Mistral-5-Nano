// load_check.cpp - nano_load_check: loads Mistral 5 Nano and checks what the load produced against the files: routed
// expert products (NVFP4 after the conversion, through kern::prod) against the MXFP4 bytes as shipped, the fused GDP
// and DSA input products against their tensors, an embedding row. Prints the load time and the GPU memory. Exit 0/1.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 180 build\nanoeng\bin\nano_load_check.exe [--models dir] [--blocks N]
// --plan-only prints what the load would place (no CUDA context: may run without gpu.ps1). --trunk8 / --head8: the
// block linears / the head as K8 (the fused products then checked with K8's tolerance). --trunk4 [groups]: the block
// linears (all, or e.g. gdp,dsa) as NVFP4: the fused products checked with NVFP4's tolerance, and some NVFP4 matrices
// byte for byte against a host quantization of the file's BF16 (convert.h, kern::prod_nvfp4_layout), with the weights'
// relative error for both scale choices (RTN, search). --t4-rtn: RTN scales. --trunk4-skip 0-2,38-39: those blocks
// left out of trunk4. --trunk4-file <side file>: the matrices it holds checked byte for byte against the side file's
// codes and scales (laid out by kern::prod_nvfp4_layout), scale2 bit for bit, with the weights' relative error of its
// values next to RTN's and search's.
// --mtp N: the MTP head too, and the forward buffers for drafts of N.
// --moe-sparse: w2 unit-major (its expert products are then not checked). --expert-s2 (with moe_sparse, lever 61):
// the experts' scales in the 2-bit form: every block scale of the checked experts' w1 and w2 against the file's E8M0
// (clamped as the conversion to E4M3 does), scale2 bit for bit, and the w1 products through kern::prod on the loaded
// codes with the decoded scales as E4M3 in a scratch (the test's, not the server's).
// With --moe-sparse also the dead-unit mask (MoeW::alive): the dead units per expert layer, and for 80 experts every w2
// value decoded from the loaded unit-major codes and scales: a unit is dead in the mask exactly when all its 768 values
// are 0, and every unit whose codes are all +-0 in the file is dead (the mask may hold more: re-rounded blocks).
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <format>
#include <random>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/kern/prod/prod.h"
#include "src/load/fragment.h"
#include "src/nano/convert.h"
#include "src/nano/dims.h"
#include "src/nano/expert.h"
#include "src/nano/forward.h"
#include "src/nano/weights.h"

namespace {

using namespace fp4;

std::vector<uint8_t> read_tensor(const nano::Weights& w, const std::string& name) {
    const model::TensorInfo* t = w.plan().index.find(name);
    if (!t) return {};
#ifdef _MSC_VER
    std::FILE* f = _wfopen(w.plan().index.files()[t->file].c_str(), L"rb");
#else
    std::FILE* f = std::fopen(w.plan().index.files()[t->file].c_str(), "rb");
#endif
    if (!f) return {};
    std::vector<uint8_t> v(t->bytes);
#ifdef _MSC_VER
    _fseeki64(f, static_cast<long long>(t->offset), SEEK_SET);
#else   // glibc: fseeko with its 64-bit off_t
    fseeko(f, static_cast<off_t>(t->offset), SEEK_SET);
#endif
    const size_t got = std::fread(v.data(), 1, v.size(), f);
    std::fclose(f);
    if (got != v.size()) v.clear();
    return v;
}

float bf16f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// y = W x on the host from MXFP4 codes [R][K/2] and E8M0 scales [R][K/32]; x given as f16-exact values.
std::vector<double> mxfp4_gemv(const std::vector<uint8_t>& codes, const std::vector<uint8_t>& sc, int R, int K, const std::vector<float>& x) {
    static const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    std::vector<double> y(static_cast<size_t>(R));
    for (int r = 0; r < R; ++r) {
        double acc = 0;
        for (int c = 0; c < K; ++c) {
            const uint8_t b = codes[static_cast<size_t>(r) * (K / 2) + c / 2];
            const int code = c & 1 ? b >> 4 : b & 15;
            const double v = (code & 8 ? -mag[code & 7] : mag[code & 7]) * std::ldexp(1.0, sc[static_cast<size_t>(r) * (K / 32) + c / 32] - 127);
            acc += v * x[static_cast<size_t>(c)];
        }
        y[static_cast<size_t>(r)] = acc;
    }
    return y;
}

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
#else   // the same folders as WSL sees them
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
#endif
    int max_blocks = fp4::profile::kBlocks;
    bool plan_only = false;
    int mtp = 0;
    nano::PlanOptions po;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--plan-only") plan_only = true;
        else if (std::string(argv[i]) == "--trunk8") po.trunk8 = true;
        else if (std::string(argv[i]) == "--head8") po.head8 = true;
        else if (std::string(argv[i]) == "--trunk4") {
            const bool list = i + 1 < argc && argv[i + 1][0] != '-';
            const int g = list ? nano::parse_trunk4(argv[++i]) : static_cast<int>(nano::kT4All);
            if (g < 0) return std::printf("FAIL --trunk4 %s: groups are gdp, dsa, dense, shared, latent, mtp (or all)\n", argv[i]), 1;
            po.trunk4 = static_cast<unsigned>(g);
        }
        else if (std::string(argv[i]) == "--t4-rtn") po.t4_search = false;
        else if (i + 1 < argc && std::string(argv[i]) == "--trunk4-skip") {
            const long long b = nano::parse_blocks(argv[++i]);
            if (b < 0) return std::printf("FAIL --trunk4-skip %s: block numbers 0..39 and ranges joined by commas\n", argv[i]), 1;
            po.trunk4_skip = static_cast<uint64_t>(b);
        }
        else if (i + 1 < argc && std::string(argv[i]) == "--trunk4-file") po.trunk4_file = argv[++i];
        else if (i + 1 < argc && std::string(argv[i]) == "--vq") po.vq_dir = argv[++i];   // Flash: the hVQ release's folder
        else if (std::string(argv[i]) == "--vq-r13") po.vq_residual = false;
        else if (i + 1 < argc && std::string(argv[i]) == "--models") models = argv[++i];
        else if (i + 1 < argc && std::string(argv[i]) == "--blocks") max_blocks = std::atoi(argv[++i]);
        else if (i + 1 < argc && std::string(argv[i]) == "--mtp") mtp = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--moe-sparse") po.moe_sparse = true;
        else if (std::string(argv[i]) == "--expert-s2") po.moe_sparse = po.expert_s2 = true;
    }
    po.end_block = max_blocks;
    po.mtp = mtp > 0;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    std::printf("plan: %zu tensors, %zu read blocks, %.2f GB to read, device %.3f GiB, mapped %.3f GiB\n", plan->index.tensors().size(),
                plan->chunks.size(), plan->read_bytes() / 1e9, plan->device_bytes() / 1073741824.0, plan->mapped_bytes() / 1073741824.0);
    if (po.trunk8 || po.head8 || po.trunk4)
        std::printf("quantized: trunk8 %d, head8 %d, trunk4 %s%s; %zu matrices (%d NVFP4), %zu staged passes of at most %.0f MiB\n", po.trunk8,
                    po.head8, nano::trunk4_text(po.trunk4).c_str(), po.t4_search ? "" : " (RTN scales)",
                    plan->qmats.size(), plan->n_q4, plan->passes.size() - 1, plan->stage_bytes() / 1048576.0);
    if (po.trunk4)
        std::printf("trunk4: blocks left out: %s; %d of %d NVFP4 matrices from the side file %s\n", nano::blocks_text(po.trunk4_skip).c_str(),
                    plan->n_t4_file, plan->n_q4, po.trunk4_file.empty() ? "(none)" : po.trunk4_file.string().c_str());
    if (plan_only) {
        const char* names[] = {"trunk (BF16, head incl.)", "expert codes", "expert scales", "expert scale2", "K8 linears", "NVFP4 linears",
                               "f16 rows (NVFP4 inputs)", "staging (load only)"};
        const uint32_t regs[] = {plan->r_dense, plan->r_codes, plan->r_scales, plan->r_scale2, plan->r_k8, plan->r_q4, plan->r_h16, plan->r_stage};
        for (int i = 0; i < 8; ++i)
            if (regs[i] != nano::Plan::kNone) std::printf("  %-24s %8.3f GiB\n", names[i], plan->regions[regs[i]].bytes / 1073741824.0);
        if (plan->r_vq != nano::Plan::kNone)
            std::printf("  %-24s %8.3f GiB (%zu layers; residuals %.3f GiB for %d layer-experts)\n", "hVQ experts", plan->regions[plan->r_vq].bytes / 1073741824.0,
                        plan->vq.layers(), plan->vq.residual_bytes / 1073741824.0, plan->vq.residual_experts);
        nano::ForwardOptions fo{};
        fo.mtp = mtp;
        std::printf("  forward buffers (nano_run defaults: chunk %d, context %d, mtp %d) %.3f GiB\n", fo.max_chunk, fo.max_context, fo.mtp,
                    nano::Forward::device_bytes(fo) / 1073741824.0);
        return 0;
    }
    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    const size_t scratch = 64ull << 20;
    auto arena = gpu::Arena::create(plan->device_bytes() + scratch);
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    auto wr = nano::load(std::move(*plan), **arena, stream->get());
    if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
    const nano::Weights& W = **wr;
    const auto& st = W.stats;
    std::printf("load: %.2f s total (mapped alloc %.2f s, reads %.2f s = %.2f GB/s, experts to NVFP4 %.3f s)\n", st.total_s,
                st.mapped_alloc_s, st.io_s, st.read_bytes / st.io_s / 1e9, st.experts_s);
    if (st.stage_passes)
        std::printf("quantized: K8 %.3f GiB, NVFP4 %.3f GiB from %d staged passes through a %.3f GiB BF16 buffer (freed), %.2f s\n",
                    st.k8_bytes / 1073741824.0, st.q4_bytes / 1073741824.0, st.stage_passes, st.stage_bytes / 1073741824.0, st.stage_s);
    std::printf("experts: %llu NVFP4 blocks, %llu re-rounded (%.4f %%), %llu codes changed\n", static_cast<unsigned long long>(st.expert_blocks),
                static_cast<unsigned long long>(st.inexact_blocks), 100.0 * st.inexact_blocks / st.expert_blocks,
                static_cast<unsigned long long>(st.changed_codes));
    if (W.expert_s2())
        std::printf("expert_s2: scales %.3f GiB in the 2-bit form (%.3f GiB as E4M3), %llu escape entries of %u\n",
                    W.plan().regions[W.plan().r_scales].bytes / 1073741824.0,
                    static_cast<double>(W.plan().expert_layers()) * nano::kExperts * nano::kExpertScales / 1073741824.0,
                    static_cast<unsigned long long>(st.s2_escapes), nano::kS2EscMax);
    if (!st.dead_units.empty()) {
        uint64_t all = 0;
        std::string per;
        for (size_t l = 0; l < st.dead_units.size(); ++l) all += st.dead_units[l], per += std::format(" {}", st.dead_units[l]);
        std::printf("dead units (w2 codes all +-0): %llu of %llu (%.3f %%); per expert layer:%s\n", static_cast<unsigned long long>(all),
                    static_cast<unsigned long long>(st.dead_units.size()) * nano::kExperts * nano::kExpertHidden,
                    100.0 * all / (static_cast<double>(st.dead_units.size()) * nano::kExperts * nano::kExpertHidden), per.c_str());
    }
    if (auto pl = (*arena)->verify(); pl) std::printf("%s", pl->report.c_str());
    std::printf("%s", (*arena)->budget().c_str());

    auto x_span = (*arena)->device(scratch, 256, "test scratch");
    if (!x_span) return std::printf("FAIL %s\n", x_span.error().message.c_str()), 1;
    auto* xd = static_cast<uint16_t*>(x_span->ptr);
    float* yd = reinterpret_cast<float*>(static_cast<uint8_t*>(x_span->ptr) + (16 << 20));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    bool ok = true;

    // 1. Routed experts: NVFP4 product vs host MXFP4 from the file (x rounded to f16-exact values).
    struct Case { int block_moe, expert, which; };
    const Case cases[] = {{0, 0, 0}, {0, 0, 1}, {0, 511, 1}, {13, 77, 0}, {27, 300, 1}, {27, 5, 0}};
    std::vector<uint8_t> esc_host;
    if (W.expert_s2()) {
        esc_host.resize(nano::kS2EscMax * nano::kS2EscBytes);
        cudaMemcpy(esc_host.data(), W.plan().regions[W.plan().r_esc].ptr, esc_host.size(), cudaMemcpyDeviceToHost);
    }
    for (const Case& cs : cases) {
        if (cs.block_moe >= W.plan().moe_layers) continue;
        if (W.expert_s2()) {   // every block scale against the file, scale2, and (w1) the product on the decoded scales
            const nano::MoeW& m = W.moe[static_cast<size_t>(cs.block_moe)];
            int mixer = -1;
            for (const nano::Block& b : W.config.blocks)
                if (b.moe == cs.block_moe) mixer = b.mixer;
            const int R = cs.which ? nano::kLatent : nano::kExpertHidden, K = cs.which ? nano::kExpertHidden : nano::kLatent, C = K / 32;
            const std::string base = std::format("layers.{}.experts.{}.w{}.", mixer, cs.expert, cs.which + 1);
            const auto codes = read_tensor(W, base + "weight"), sc = read_tensor(W, base + "weight_scale");
            if (codes.empty() || sc.empty()) return std::printf("FAIL cannot read %s\n", base.c_str()), 1;
            std::vector<uint8_t> s2(cs.which ? nano::kS2W2 : nano::kS2W1);
            cudaMemcpy(s2.data(), m.scales + static_cast<size_t>(cs.expert) * nano::kExpertS2 + (cs.which ? nano::kS2W1 : 0), s2.size(),
                       cudaMemcpyDeviceToHost);
            const int top = *std::max_element(sc.begin(), sc.end());
            size_t bad = 0;
            for (int r = 0; r < R; ++r)
                for (int b = 0; b < C; ++b) {
                    const int want = std::max(static_cast<int>(sc[static_cast<size_t>(r) * C + b]) - top + 8, -9);
                    bad += want != (cs.which ? nano::s2_w2_rel(s2.data(), esc_host.data(), r, b) : nano::s2_w1_rel(s2.data(), r, b));
                }
            const float s2want = std::ldexp(1.f, top - 127 - 8), s2got = m.scale2_host[static_cast<size_t>(2 * cs.expert + cs.which)];
            const bool pass = bad == 0 && std::memcmp(&s2want, &s2got, 4) == 0;
            ok = ok && pass;
            std::printf("%s expert scales %s: %zu of %d blocks differ from the file's (clamped), scale2 %s\n", pass ? "ok  " : "FAIL", base.c_str(),
                        bad, R * C, std::memcmp(&s2want, &s2got, 4) == 0 ? "the same" : "DIFFERS");
            if (cs.which) continue;   // w2 is unit-major (moe_sparse): kern::prod cannot read it
            // the decoded scales as E4M3 in fragment order (scratch at yd + 4 MB), the product on the loaded codes
            std::vector<uint8_t> e4(static_cast<size_t>(R) * K / 16);
            for (int r = 0; r < R; ++r)
                for (int j = 0; j < K / 16; ++j) {
                    const int rel = nano::s2_w1_rel(s2.data(), r, j / 2);
                    e4[load::frag_scale_byte(static_cast<uint32_t>(r), static_cast<uint32_t>(j), static_cast<uint32_t>(K))] =
                        static_cast<uint8_t>(rel >= -6 ? (rel + 7) << 3 : 1 << (rel + 9));
                }
            uint8_t* sd = reinterpret_cast<uint8_t*>(yd) + (4 << 20);
            cudaMemcpy(sd, e4.data(), e4.size(), cudaMemcpyHostToDevice);
            std::vector<float> x(static_cast<size_t>(K));
            std::vector<uint16_t> xh(static_cast<size_t>(K));
            for (int c = 0; c < K; ++c) {
                const __half h = __float2half_rn(nd(rng));
                xh[static_cast<size_t>(c)] = *reinterpret_cast<const uint16_t*>(&h);
                x[static_cast<size_t>(c)] = __half2float(h);
            }
            cudaMemcpy(xd, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
            const kern::ProdMatrix pm{kern::WFmt::nvfp4, R, K, m.w1_chains, m.codes + static_cast<size_t>(cs.expert) * nano::kExpertCodes, sd, s2got};
            if (cudaError_t e = kern::prod(pm, kern::XFmt::x16, xd, K, yd, R, 1, nullptr, stream->get(), false); e != cudaSuccess)
                return std::printf("FAIL prod: %s\n", cudaGetErrorString(e)), 1;
            cudaStreamSynchronize(stream->get());
            std::vector<float> y(static_cast<size_t>(R));
            cudaMemcpy(y.data(), yd, y.size() * 4, cudaMemcpyDeviceToHost);
            const auto ref = mxfp4_gemv(codes, sc, R, K, x);
            double num = 0, den = 0;
            for (int r = 0; r < R; ++r) {
                const double d = y[static_cast<size_t>(r)] - ref[static_cast<size_t>(r)];
                num += d * d, den += ref[static_cast<size_t>(r)] * ref[static_cast<size_t>(r)];
            }
            const bool ppass = std::sqrt(num / den) < 1e-5;
            ok = ok && ppass;
            std::printf("%s expert product %s on the decoded scales: relative L2 error %.2e\n", ppass ? "ok  " : "FAIL", base.c_str(), std::sqrt(num / den));
            continue;
        }
        if (W.w2_units() && cs.which) continue;   // unit-major w2: kern::prod cannot read it
        const nano::MoeW& m = W.moe[static_cast<size_t>(cs.block_moe)];
        int mixer = -1;
        for (const nano::Block& b : W.config.blocks)
            if (b.moe == cs.block_moe) mixer = b.mixer;
        const int R = cs.which ? nano::kLatent : nano::kExpertHidden, K = cs.which ? nano::kExpertHidden : nano::kLatent;
        const std::string base = std::format("layers.{}.experts.{}.w{}.", mixer, cs.expert, cs.which + 1);
        const auto codes = read_tensor(W, base + "weight"), sc = read_tensor(W, base + "weight_scale");
        if (codes.empty() || sc.empty()) return std::printf("FAIL cannot read %s\n", base.c_str()), 1;
        std::vector<float> x(static_cast<size_t>(K));
        std::vector<uint16_t> xh(static_cast<size_t>(K));
        for (int c = 0; c < K; ++c) {
            const __half h = __float2half_rn(nd(rng));
            xh[static_cast<size_t>(c)] = *reinterpret_cast<const uint16_t*>(&h);
            x[static_cast<size_t>(c)] = __half2float(h);
        }
        cudaMemcpy(xd, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        const kern::ProdMatrix pm = cs.which ? m.w2(cs.expert) : m.w1(cs.expert);
        if (cudaError_t e = kern::prod(pm, kern::XFmt::x16, xd, K, yd, R, 1, nullptr, stream->get(), false); e != cudaSuccess)
            return std::printf("FAIL prod: %s\n", cudaGetErrorString(e)), 1;
        cudaStreamSynchronize(stream->get());
        std::vector<float> y(static_cast<size_t>(R));
        cudaMemcpy(y.data(), yd, y.size() * 4, cudaMemcpyDeviceToHost);
        const auto ref = mxfp4_gemv(codes, sc, R, K, x);
        double num = 0, den = 0, mx = 0;
        for (int r = 0; r < R; ++r) {
            const double d = y[static_cast<size_t>(r)] - ref[static_cast<size_t>(r)];
            num += d * d, den += ref[static_cast<size_t>(r)] * ref[static_cast<size_t>(r)];
            mx = std::max(mx, std::fabs(d));
        }
        const double rel = std::sqrt(num / den);
        const bool pass = rel < 1e-5;
        ok = ok && pass;
        std::printf("%s expert product %s (scale2 %.3g): relative L2 error %.2e, max abs %.2e\n", pass ? "ok  " : "FAIL", base.c_str(),
                    pm.scale2, rel, mx);
    }

    // 1b. The dead-unit mask against the loaded w2 values and the file's codes (moe_sparse: w2 unit-major).
    if (W.w2_units()) {
        struct Set { int moe, e0, n; };
        const Set sets[] = {{0, 0, 64}, {13, 77, 1}, {27, 0, 15}};
        static const float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        auto e4m3 = [](uint8_t b) {   // a non-negative E4M3 scale byte
            const int ex = (b >> 3) & 15, mt = b & 7;
            return ex ? std::ldexp(1.f + mt / 8.f, ex - 7) : std::ldexp(static_cast<float>(mt), -9);
        };
        uint64_t units = 0, dead = 0, rerounded = 0, wrong = 0, missed = 0;
        std::vector<uint8_t> uc(nano::kExpertMatCodes), us(W.expert_s2() ? nano::kS2W2 : nano::kExpertMatScales);
        std::vector<uint32_t> mask(nano::kExpertAliveWords);
        for (const Set& set : sets) {
            if (set.moe >= W.plan().moe_layers) continue;
            const nano::MoeW& m = W.moe[static_cast<size_t>(set.moe)];
            int mixer = -1;
            for (const nano::Block& b : W.config.blocks)
                if (b.moe == set.moe) mixer = b.mixer;
            for (int e = set.e0; e < set.e0 + set.n; ++e) {
                const auto fc = read_tensor(W, std::format("layers.{}.experts.{}.w2.weight", mixer, e));   // [768][2048]
                if (fc.size() != nano::kExpertMatCodes || !m.alive) return std::printf("FAIL dead-unit mask: layer %d expert %d\n", set.moe, e), 1;
                cudaMemcpy(uc.data(), m.codes + static_cast<size_t>(e) * nano::kExpertCodes + nano::kExpertMatCodes, uc.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(us.data(), m.scales + (W.expert_s2() ? static_cast<size_t>(e) * nano::kExpertS2 + nano::kS2W1
                                                                : static_cast<size_t>(e) * nano::kExpertScales + nano::kExpertMatScales),
                           us.size(), cudaMemcpyDeviceToHost);
                cudaMemcpy(mask.data(), m.alive + static_cast<size_t>(e) * nano::kExpertAliveWords, mask.size() * 4, cudaMemcpyDeviceToHost);
                for (int j = 0; j < nano::kExpertHidden; ++j) {
                    bool zero = true, file_zero = true;
                    for (int r = 0; r < nano::kLatent; ++r) {
                        const int code = (uc[static_cast<size_t>(j) * (nano::kLatent / 2) + r / 2] >> (4 * (r & 1))) & 15;
                        const float sc = W.expert_s2() ? std::ldexp(1.f, nano::s2_w2_rel(us.data(), esc_host.data(), r, j / 32))
                                                       : e4m3(us[static_cast<size_t>(j / 32) * nano::kLatent + r]);
                        zero = zero && kMag[code & 7] * sc == 0.f;
                        file_zero = file_zero && ((fc[static_cast<size_t>(r) * (nano::kExpertHidden / 2) + j / 2] >> (4 * (j & 1))) & 7) == 0;
                    }
                    const bool is_dead = !((mask[static_cast<size_t>(j / 32)] >> (j & 31)) & 1u);
                    ++units, dead += is_dead, rerounded += is_dead && !file_zero;
                    wrong += is_dead != zero, missed += file_zero && !is_dead;
                }
            }
        }
        const bool pass = units > 0 && wrong == 0 && missed == 0;
        ok = ok && pass;
        std::printf("%s dead-unit mask: %llu units of 80 experts decoded, %llu dead (%llu of them only after re-rounding), %llu where the mask "
                    "and the decoded values disagree, %llu all-zero in the file but alive in the mask\n", pass ? "ok  " : "FAIL",
                    static_cast<unsigned long long>(units), static_cast<unsigned long long>(dead), static_cast<unsigned long long>(rerounded),
                    static_cast<unsigned long long>(wrong), static_cast<unsigned long long>(missed));
    }

    // 2. The fused GDP / DSA input products: rows of each part against the BF16 tensor in the file.
    auto check_fused = [&](const nano::Linear& lm, int mixer, std::initializer_list<std::pair<const char*, int>> parts) {
        const int M = lm.rows();
        // K8 (trunk8): int8 rows with a scale per row, so the product carries their rounding (about 0.4 % of a row's
        // largest weight per value); NVFP4 (trunk4): 4-bit codes under a scale per 16 values; BF16: only the summation
        // order
        const double tol = lm.is8() || lm.is4() ? 2e-2 : 1e-5;
        std::vector<float> x(nano::kDim);
        std::vector<uint16_t> xb(nano::kDim);
        for (int c = 0; c < nano::kDim; ++c) {
            const __nv_bfloat16 b = __float2bfloat16_rn(nd(rng));
            xb[static_cast<size_t>(c)] = *reinterpret_cast<const uint16_t*>(&b);
            x[static_cast<size_t>(c)] = __bfloat162float(b);
        }
        cudaMemcpy(xd, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice);
        nano::linear(lm, xd, nano::kDim, yd, M, 1, stream->get());
        cudaStreamSynchronize(stream->get());
        std::vector<float> y(static_cast<size_t>(M));
        cudaMemcpy(y.data(), yd, y.size() * 4, cudaMemcpyDeviceToHost);
        int row0 = 0;
        for (const auto& [name, rows] : parts) {
            const auto t = read_tensor(W, std::format("layers.{}.attention.{}.weight", mixer, name));
            double worst = 0;
            for (int r : {0, rows / 2, rows - 1}) {
                double acc = 0, mag = 0;
                for (int c = 0; c < nano::kDim; ++c) {
                    uint16_t b;
                    std::memcpy(&b, t.data() + (static_cast<size_t>(r) * nano::kDim + c) * 2, 2);
                    acc += static_cast<double>(bf16f(b)) * x[static_cast<size_t>(c)];
                    mag += std::fabs(static_cast<double>(bf16f(b)) * x[static_cast<size_t>(c)]);
                }
                worst = std::max(worst, std::fabs(y[static_cast<size_t>(row0 + r)] - acc) / (mag + 1e-30));
            }
            const bool pass = worst < tol;
            ok = ok && pass;
            std::printf("%s fused product layer %d %s rows %d..: error %.2e of sum|p|%s\n", pass ? "ok  " : "FAIL", mixer, name, row0, worst,
                        lm.is8() ? " (K8)" : lm.is4() ? " (NVFP4)" : "");
            row0 += rows;
        }
    };
    check_fused(W.gdp[0].in, W.config.blocks[0].mixer,
                {{"wq", nano::kGdpQ}, {"wk", nano::kGdpK}, {"wv", nano::kGdpV}, {"wo_gate", nano::kGdpGate}, {"w_decay", 24}, {"w_beta", 72}});
    for (size_t bi = static_cast<size_t>(W.end_block()); bi-- > 0;)
        if (W.config.blocks[bi].kind == nano::Mixer::dsa) {   // the last attention layer loaded
            check_fused(W.dsa[static_cast<size_t>(W.config.blocks[bi].dsa)].in, W.config.blocks[bi].mixer, {{"wq", 4096}, {"wk", 256}, {"wv", 256}});
            break;
        }

    // 2b. trunk4: NVFP4 matrices byte for byte against a host quantization of the file's BF16 rows (the same rounding
    // functions, convert.h; the fragment order from kern::prod_nvfp4_layout), scale2 bit for bit; and the weights'
    // relative L2 error with RTN and with searched block scales.
    // The side file (only its folder's *.safetensors are indexed: it should be alone there).
    model::TensorIndex side;
    if (!W.plan().t4_file.empty()) {
        auto si = model::TensorIndex::open(W.plan().t4_file.parent_path());
        if (!si) return std::printf("FAIL %s\n", si.error().message.c_str()), 1;
        side = std::move(*si);
    }
    auto side_read = [&](const std::string& name) -> std::vector<uint8_t> {
        const model::TensorInfo* t = side.find(name);
        if (!t) return {};
#ifdef _MSC_VER
        std::FILE* f = _wfopen(side.files()[t->file].c_str(), L"rb");
#else
        std::FILE* f = std::fopen(side.files()[t->file].c_str(), "rb");
#endif
        if (!f) return {};
        std::vector<uint8_t> v(t->bytes);
#ifdef _MSC_VER
        _fseeki64(f, static_cast<long long>(t->offset), SEEK_SET);
#else   // glibc: fseeko with its 64-bit off_t
        fseeko(f, static_cast<off_t>(t->offset), SEEK_SET);
#endif
        const size_t got = std::fread(v.data(), 1, v.size(), f);
        std::fclose(f);
        if (got != v.size()) v.clear();
        return v;
    };
    auto check_q4 = [&](const nano::Linear& lm, const std::string& what, std::initializer_list<std::string> names) {
        if (!lm.is4()) return;
        const int M = lm.bf.M, K = lm.bf.K;
        bool from_file = false;
        for (const nano::QMat& q : W.plan().qmats)
            if (q.fmt == nano::QFmt::nvfp4 && static_cast<const uint8_t*>(W.plan().regions[W.plan().r_q4].ptr) + q.offset == lm.bf.w)
                from_file = q.from_file;
        const size_t MK = static_cast<size_t>(M) * K;
        std::vector<float> wv;
        wv.reserve(MK);
        for (const std::string& n : names) {
            const auto t = read_tensor(W, n);
            for (size_t i = 0; i + 1 < t.size() && wv.size() < MK; i += 2) {
                uint16_t b;
                std::memcpy(&b, t.data() + i, 2);
                wv.push_back(bf16f(b));
            }
        }
        if (wv.size() != MK) {
            ok = false;
            std::printf("FAIL NVFP4 %s: %zu of %zu BF16 values read from the file\n", what.c_str(), wv.size(), MK);
            return;
        }
        float amax = 0.f;
        for (float v : wv) amax = std::max(amax, std::fabs(v));
        float scale2 = nano::nvfp4_scale2(amax);
        const bool search = W.plan().t4_search;
        std::vector<uint8_t> codes(MK / 2), scales(MK / 16);
        double err_file = -1;
        float file_s2 = 0.f;
        if (from_file) {   // the side file's codes, scales and scale2 (a fused matrix's tensors one below the other)
            size_t c0 = 0, s0 = 0;
            bool got = true;
            for (const std::string& n : names) {
                const auto c = side_read(n), sc = side_read(n + "_scale"), s2 = side_read(n + "_scale_2");
                float v = 0.f;
                if (s2.size() == 4) std::memcpy(&v, s2.data(), 4);
                got = got && s2.size() == 4 && c0 + c.size() <= codes.size() && s0 + sc.size() <= scales.size() &&
                      (c0 == 0 || std::memcmp(&v, &file_s2, 4) == 0);
                if (!got) break;
                std::memcpy(codes.data() + c0, c.data(), c.size()), std::memcpy(scales.data() + s0, sc.data(), sc.size());
                c0 += c.size(), s0 += sc.size(), file_s2 = v;
            }
            if (!got || c0 != codes.size() || s0 != scales.size()) {
                ok = false;
                std::printf("FAIL NVFP4 %s: the side file's tensors are missing, short or disagree on scale2\n", what.c_str());
                return;
            }
            double e = 0;
            for (size_t i = 0; i < MK; ++i) {
                const uint8_t code = (codes[i / 2] >> (4 * (i & 1))) & 15u;
                const double d = wv[i] - static_cast<double>(nano::e2m1_value(code)) * nano::e4m3_value(scales[i / 16]) * file_s2;
                e += d * d;
            }
            err_file = e;
        }
        double err[2] = {}, w2 = 0;   // RTN, search
        for (size_t blk = 0; blk < MK / 16; ++blk) {
            const float* x = &wv[blk * 16];
            for (int mode = 0; mode < 2; ++mode) {
                uint32_t c[2];
                const uint8_t sb = nano::nvfp4_block(x, scale2, mode == 1, c);
                const double sv = static_cast<double>(nano::e4m3_value(sb)) * scale2;
                for (int j = 0; j < 16; ++j) {
                    const double d = x[j] - nano::e2m1_value((c[j >> 3] >> (4 * (j & 7))) & 15u) * sv;
                    err[mode] += d * d;
                }
                if (!from_file && (mode == 1) == search) {
                    scales[blk] = sb;
                    std::memcpy(&codes[blk * 8], c, 8);
                }
            }
            for (int j = 0; j < 16; ++j) w2 += static_cast<double>(x[j]) * x[j];
        }
        std::vector<uint8_t> cf(MK / 2), sf(MK / 16), dc(MK / 2), ds(MK / 16);
        kern::prod_nvfp4_layout(codes.data(), scales.data(), M, K, cf.data(), sf.data());
        cudaMemcpy(dc.data(), lm.bf.w, dc.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(ds.data(), lm.bf.s, ds.size(), cudaMemcpyDeviceToHost);
        size_t bad_c = 0, bad_s = 0;
        for (size_t i = 0; i < dc.size(); ++i) bad_c += dc[i] != cf[i];
        for (size_t i = 0; i < ds.size(); ++i) bad_s += ds[i] != sf[i];
        if (from_file) scale2 = file_s2;
        const bool pass = bad_c == 0 && bad_s == 0 && std::memcmp(&scale2, &lm.bf.scale2, 4) == 0;
        ok = ok && pass;
        std::printf("%s NVFP4 %s %dx%d (chains %d, scale2 %.4g%s): %zu of %zu code bytes, %zu of %zu scale bytes differ from the %s; "
                    "weights' relative L2 error RTN %.4f, search %.4f",
                    pass ? "ok  " : "FAIL", what.c_str(), M, K, lm.bf.chains, lm.bf.scale2, scale2 == lm.bf.scale2 ? "" : " DIFFERS", bad_c, dc.size(),
                    bad_s, ds.size(), from_file ? "side file" : "host quantization", std::sqrt(err[0] / w2), std::sqrt(err[1] / w2));
        if (from_file) std::printf(", side file %.4f (loaded)\n", std::sqrt(err_file / w2));
        else std::printf("%s\n", search ? " (loaded: search)" : " (loaded: RTN)");
    };
    {
        const nano::Block& b0 = W.config.blocks[0];
        const std::string A = std::format("layers.{}.attention.", b0.mixer);
        if (b0.kind == nano::Mixer::gdp) {
            check_q4(W.gdp[static_cast<size_t>(b0.gdp)].in, "GDP input " + A,
                     {A + "wq.weight", A + "wk.weight", A + "wv.weight", A + "wo_gate.weight", A + "w_decay.weight", A + "w_beta.weight"});
            check_q4(W.gdp[static_cast<size_t>(b0.gdp)].wo, A + "wo", {A + "wo.weight"});
        }
        for (int bi = W.first_block(); bi < W.end_block(); ++bi) {
            const nano::Block& b = W.config.blocks[static_cast<size_t>(bi)];
            const std::string F = std::format("layers.{}.", b.ffn_tensors);
            if (b.ffn == nano::Ffn::dense && b.dense == 0) check_q4(W.dense[0].w2, F + "ffn.ffn.w2", {F + "ffn.ffn.w2.weight"});
            if (b.ffn == nano::Ffn::moe && b.moe == W.plan().moe_first) {
                const nano::MoeW& m = W.moe[static_cast<size_t>(b.moe)];
                check_q4(m.up, F + "routed_expert_up_proj", {F + "routed_expert_up_proj.weight"});
                check_q4(m.sh_w1, F + "shared_experts.w1", {F + "shared_experts.w1.weight"});
            }
            if (b.kind == nano::Mixer::dsa && b.dsa == 0) {
                const std::string D = std::format("layers.{}.attention.", b.mixer);
                check_q4(W.dsa[0].in, "DSA input " + D, {D + "wq.weight", D + "wk.weight", D + "wv.weight"});
            }
        }
    }

    // 3. An embedding row from mapped memory.
    {
        const int id = 123457;
        const auto t = W.plan().index.find("tok_embeddings.weight");
#ifdef _MSC_VER
        std::FILE* f = _wfopen(W.plan().index.files()[t->file].c_str(), L"rb");
#else
        std::FILE* f = std::fopen(W.plan().index.files()[t->file].c_str(), "rb");
#endif
        std::vector<uint16_t> row(nano::kDim);
#ifdef _MSC_VER
        _fseeki64(f, static_cast<long long>(t->offset) + static_cast<long long>(id) * nano::kDim * 2, SEEK_SET);
#else   // glibc: fseeko with its 64-bit off_t
        fseeko(f, static_cast<off_t>(t->offset) + static_cast<off_t>(id) * nano::kDim * 2, SEEK_SET);
#endif
        const size_t got = std::fread(row.data(), 2, row.size(), f);
        std::fclose(f);
        // W.embed is the GPU's address of the mapped memory; the host reads it through its own address, which differs
        // where CUDA cannot use host pointers for registered memory (WSL 2: a read of W.embed there faulted)
        const auto* embed = static_cast<const uint16_t*>(W.plan().regions[W.plan().r_embed].host);
        const bool pass = got == row.size() && std::memcmp(row.data(), embed + static_cast<size_t>(id) * nano::kDim, nano::kDim * 2) == 0;
        ok = ok && pass;
        std::printf("%s embedding row %d equals the file\n", pass ? "ok  " : "FAIL", id);
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
