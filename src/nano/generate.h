// generate.h - one sequence through a Forward from its prompt to its last token, for the tools and tests (nano_run,
// nano_golden): greedy on the device or sampled on the host (sample.h), with MTP speculative rounds when asked. The
// server's engine has its own loop (engine.cpp) with the same rules.
//
// A speculative round (mtp = N > 0): the head drafts N tokens after the token x not yet fed; the trunk verifies
// [x, d1 .. dN] as one window; row j's token is chosen exactly as without drafts (greedy, or the sampler keyed by the
// position) and the drafts are kept while they equal those choices (sample-then-compare). So the tokens are those of
// mtp = 0, draft quality changes only the speed.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "src/nano/forward.h"
#include "src/nano/sample.h"

namespace fp4::nano {

struct GenOptions {
    int n = 64;                          // tokens to write at most
    SampleParams sp;                     // temperature <= 0 and no penalties: greedy on the device
    int mtp = 0;                         // draft tokens per round (0 .. the Forward's mtp)
    // Sampled rows (no penalties) from the GPU's candidates (sample_dev.h), as the engine samples; false: every row read
    // whole on the host (slow: sampled round times then are not the engine's). The same tokens for top_p = 1.
    bool cand = false;
    bool stop = true;                    // stop after an end id
    std::vector<int32_t> end_ids = {2};  // </s>
    // Tests: the head's drafts replaced by these tokens (the continuation without drafts, output index i), every one
    // with i % 5 == 3 made wrong: windows kept whole and cut at every row even where the head's drafts never match.
    std::span<const int32_t> oracle;
};

struct GenStats {
    double prompt_ms = 0, decode_ms = 0;   // decode: after the first token, to the last
    int rounds = 0;                        // decode rounds (steps, or draft + verify)
    int drafted = 0, accepted = 0;         // draft tokens proposed and kept
    std::vector<double> round_ms;          // wall time of each round
    std::vector<double> draft_ms, verify_ms;   // mtp: per round, draft() and the window's step() + argmax
};

// Resets `slot`, reads the prompt, writes up to o.n tokens.
Result<std::vector<int32_t>> generate(Forward& F, int slot, std::span<const int32_t> prompt, const GenOptions& o, GenStats* st = nullptr);

}  // namespace fp4::nano
