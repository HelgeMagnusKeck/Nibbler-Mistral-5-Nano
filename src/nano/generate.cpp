// generate.cpp - generate.h: the prompt, then steps of one token or MTP rounds of draft + verify + accept.
#include "src/nano/generate.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include <cuda_runtime.h>

#include "src/nano/dims.h"
#include "src/nano/sample_dev.h"

namespace fp4::nano {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

}  // namespace

Result<std::vector<int32_t>> generate(Forward& F, int slot, std::span<const int32_t> prompt, const GenOptions& o, GenStats* st) {
    GenStats local;
    GenStats& S = st ? *st : local;
    S = GenStats{};
    if (o.mtp < 0 || o.mtp > F.mtp()) return fail("{} draft tokens per round; the forward pass was made for {}", o.mtp, F.mtp());
    const bool greedy = o.sp.temperature <= 0.0f && !(o.sp.penalized() && o.sp.last_n > 0);
    Sampler sampler;
    std::vector<float> row(kVocab);
    std::vector<int32_t> history(prompt.begin(), prompt.end()), out, amax(4);
    // o.cand: sampled rows from the GPU's candidates, as the engine samples (every token that can be drawn reaches the
    // host, not the 1 MB row), so sampled round times are the engine's
    const bool use_cand = o.cand && !greedy && o.sp.temperature > 0.0f && !o.sp.penalized() && !(o.sp.top_p < 1.0f && o.sp.top_k > 0);
    CandBuffers cand;
    if (use_cand) FP4_CUDA(cand.alloc(1 + o.mtp));
    auto find_cand = [&]() -> Result<void> {
        CandArgs a;
        a.logits = F.logits(), a.ld = kVocab, a.V = kVocab, a.n = std::min(F.logit_rows(), cand.rows());
        // min-p keeps z >= max + T ln(min_p); the margin keeps every token the host's float test could keep (engine.cpp)
        const float rel = -40.0f * o.sp.temperature, relp = o.sp.min_p > 0.0f ? o.sp.temperature * (std::log(o.sp.min_p) - 1e-3f) : rel;
        for (int r = 0; r < a.n; ++r) a.T[r] = o.sp.temperature, a.rel[r] = std::max(rel, relp), a.want_sum[r] = o.sp.top_p < 1.0f;
        FP4_CUDA(cand.find(a, F.stream()));
        FP4_CUDA(cudaStreamSynchronize(F.stream()));
        return {};
    };
    // The token of logits row r of the last pass, drawn for the next position of the history.
    auto choose = [&](int r) -> Result<int32_t> {
        if (greedy) return amax[static_cast<size_t>(r)];
        const uint32_t at = static_cast<uint32_t>(history.size());
        if (use_cand && r < cand.rows() && cand.head(r).count >= 0 && cand.head(r).count <= kCandCap) {
            const CandHead& h = cand.head(r);
            return sampler.choose_from(std::span<const float>(cand.vals(r), static_cast<size_t>(h.count)),
                                       std::span<const int32_t>(cand.ids(r), static_cast<size_t>(h.count)), h.max,
                                       o.sp.top_p < 1.0f ? h.sum : -1.0, o.sp, at);
        }
        FP4_CUDA(cudaMemcpy(row.data(), F.logits() + static_cast<size_t>(r) * kVocab, row.size() * 4, cudaMemcpyDeviceToHost));
        return sampler.choose(row, o.sp, history, at);
    };
    auto argmax_rows = [&]() -> Result<void> {
        if (!greedy) return use_cand ? find_cand() : Result<void>{};
        amax.resize(static_cast<size_t>(F.logit_rows()));
        return F.argmax(amax);
    };
    auto ended = [&](int32_t id) { return o.stop && std::find(o.end_ids.begin(), o.end_ids.end(), id) != o.end_ids.end(); };

    FP4_TRY(F.reset(slot));
    const auto tp = Clock::now();
    FP4_TRY(F.run(slot, prompt, 1));
    S.prompt_ms = ms_since(tp);
    if (F.mtp() > 0) F.hot_note(prompt);   // as the engine does (forward.h hot_note)
    if (o.n <= 0) return out;
    FP4_TRY(argmax_rows());
    auto first = choose(0);
    if (!first) return std::unexpected(first.error());
    int32_t x = *first;   // chosen, not fed yet
    out.push_back(x);
    history.push_back(x);
    const auto td = Clock::now();
    std::vector<int32_t> drafts(4), ids(4);
    while (static_cast<int>(out.size()) < o.n && !ended(x) && F.pos(slot) < F.max_context()) {
        const auto tr = Clock::now();
        const int N = std::min(o.mtp, F.max_context() - F.pos(slot) - 1);   // the window ends inside the context
        if (o.mtp == 0) {
            FP4_TRY(F.step(std::span<const int>(&slot, 1), std::span<const int32_t>(&x, 1)));
            FP4_TRY(argmax_rows());
            auto y = choose(0);
            if (!y) return std::unexpected(y.error());
            x = *y;
            out.push_back(x);
            history.push_back(x);
        } else {
            drafts.assign(static_cast<size_t>(N), 0);
            FP4_TRY(F.draft(std::span<const int>(&slot, 1), std::span<const int32_t>(&x, 1), N, drafts));
            S.draft_ms.push_back(ms_since(tr));
            const auto tv = Clock::now();
            for (int k = 0; k < N; ++k) {   // draft k is the token at output index out.size() + k
                const size_t i = out.size() + static_cast<size_t>(k);
                if (i < o.oracle.size()) drafts[static_cast<size_t>(k)] = i % 5 == 3 ? (o.oracle[i] + 1) % kVocab : o.oracle[i];
            }
            ids.assign(1, x);
            ids.insert(ids.end(), drafts.begin(), drafts.end());
            FP4_TRY(F.step(std::span<const int>(&slot, 1), ids, N + 1));
            FP4_TRY(argmax_rows());
            S.verify_ms.push_back(ms_since(tv));
            int keep = 0;
            for (int j = 0; j <= N; ++j) {
                auto y = choose(j);
                if (!y) return std::unexpected(y.error());
                x = *y;
                out.push_back(x);
                history.push_back(x);
                keep = j + 1;
                if (j == N || x != drafts[static_cast<size_t>(j)] || ended(x) || static_cast<int>(out.size()) >= o.n) break;
            }
            S.drafted += N;
            S.accepted += keep - 1;
            FP4_TRY(F.accept(slot, keep));
        }
        ++S.rounds;
        S.round_ms.push_back(ms_since(tr));
    }
    S.decode_ms = ms_since(td);
    return out;
}

}  // namespace fp4::nano
