// engine.h - fp4::Engine (src/server/engine_api.h) on the Nano forward pass with N slots: a launch thread loads the
// model, then runs rounds - one prompt chunk of one reading slot, and one
// decode step for all writing slots, one token each (greedy on the device, sampled on the host, sample.h). A
// request's tokens are those it gets alone. The Sink callbacks run on that thread, cancel is latched at round
// boundaries, a status snapshot is published after every round. Text only, no routes; thinking control (ThinkControl).
// Option mtp: each decode step becomes an MTP round (generate.h): the head drafts, the trunk verifies them in one
// window per slot, a slot keeps its drafts while they equal the tokens it chooses - the same tokens as without.
// Option copy: where the text so far (prompt and written tokens) ends with tokens it held before, a slot's window
// takes the tokens that followed them there as drafts, up to `copy` of them (rewrites and edits repeat their prompt).
// The same acceptance as MTP's, so the tokens never change; only the speed does. A request's RequestSpec::prediction
// (OpenAI's `prediction` field) joins the copied text after the prompt: an edit can copy a file the prompt never held.
// Conversation cache (option cache, on): a slot keeps what it was fed after its request ends. A new request goes to
// the free slot it shares the longest usable prefix with, unless taking it would drop too much of the idle
// conversation there (slot_pick.h; else an empty slot, else the least recently used, which may start from a copy of
// another slot's snapshot and the cache entries below it: forward.h copy_rows / copy_snap) and reads only the rest:
// from the slot's own position when the prompt continues all of it, else from the latest snapshot at or before the
// first differing token with at least two tokens left. Snapshots (forward.h; README "Conversation cache"): where the
// system head ends (system prompt, tools, settings: the first [INST], from 256 tokens on), where a read starts, 2
// tokens before a prompt's end inside its last piece or where that starts (so a prompt sent again reads 2 tokens; no
// piece of a read leaves a single row), where a read's last chunk starts, and with snap_stride every snap_stride tokens
// of a read and where a prompt leaves the slot's cached tokens. When all are taken the system head end (else the
// lowest) stays unless it is the only entry, points are thinned to stay spread over the conversation, and a tail
// replaces only the slot's lowest other tail (by position). Every prompt row is read in the prompt form, so the
// reused part has the bits of a fresh read and the tokens are the same; Finish::cached_tokens, Progress::cached and
// SlotStatus::reused report it.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/server/engine_api.h"

namespace fp4::nano {

struct EngineOptions {
#ifdef _WIN32
    std::string model_dir = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
#else   // the same folders as WSL sees them
    std::string model_dir = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
#endif
    int max_context = 2048;              // tokens per request (2 .. 2^21); the caches take it x slots x the bytes per token
    int prompt_chunk = 0;                // prompt rows per pass (1..16384; 4096: 1,877 tok/s on 9.9K tokens of code, 512: 792; each
                                         // chunk reads nearly every expert). 0: 8,192 when the context asked for still fits with
                                         // its work memory (about 1.2-1.5 GiB more), else 4,096
    int prompt_budget = 0;               // prompt rows per round while any slot writes (0: a whole chunk; option, default off)
    int slots = 4;                       // requests at once (1..32)
    int end_block = 40;                  // < 40: a truncated model for tests (blocks 0..end_block-1, then the head)
    std::vector<int32_t> end_ids = {2};  // always stop (Nano's </s>), besides RequestSpec::stop_ids
    bool trunk8 = false;                 // the block linears as K8 int8 rows (half the bytes; option, default off)
    bool head8 = false;                  // the output head as K8
    unsigned trunk4 = 0;                 // weights.h kT4* groups of block linears as NVFP4 (option, default off; before trunk8)
    uint64_t trunk4_skip = 0;            // trunk4: blocks left out (bit b = block b; weights.h parse_blocks)
    std::string trunk4_file;             // trunk4: calibrated side file (weights.h PlanOptions::trunk4_file), empty: rounded at load
    int prompt_a8 = 0;                   // with trunk8: prompt chunks' K8 linears on int8 rows (forward.h; 1 row scales, 2 per 32 values)
    bool prompt_moe4 = false;            // prompt chunks' routed experts on two-term FP4 rows (forward.h; option, default off)
    bool kv8 = false;                    // attention K|V caches in the trained FP8 form (forward.h; option, default off)
    bool moe_sparse = false;             // routed experts' w2 over the hidden units in use (forward.h; option, default off)
    bool expert_s2 = true;               // with moe_sparse: the routed experts' scales as 2-bit steps (weights.h PlanOptions::
                                         // expert_s2, lever 61: the same bits, 4.6 GiB less, faster expert products); false: E4M3
    bool prompt_t4x2 = false;            // with trunk4: prompt chunks' NVFP4 block linears on two-term FP4 rows (forward.h; option, default off)
    int k8_tma = -1;                     // prompt_a8 2's group products on the TMA-fed tiles (kern/prod k8tma.cu, lever 49): 1 on,
                                         // 0 off (shape 4, the same bits, reads 2-3 % slower); -1: NIBBLER_K8_TMA decides (on unless
                                         // "0"). Process-wide (kern::prod8g_tma_select), set before the load and any graph capture
    int mtp = 0;                         // MTP draft tokens per round (0..3; option, default off)
    // with mtp: the drafts per round and slot (0 .. mtp) chosen from each draft's own probability under the head
    // (lever 56: acceptance tables by probability, learned during the run, against the measured costs of a deeper draft
    // pass and a verify row at the recent rate of tokens per ms; README "Draft depth by the drafts' probability"). The
    // copy windows are chosen as with mtp 1. Tokens unchanged (option, default off)
    bool mtp_auto = false;
    int mtp_hot = 0;                     // with mtp: drafts over this many hot ids (forward.h; 0 = the whole head)
    int copy = 0;                        // copy drafts per round and slot at most (0 off, 2..32; option, default off):
                                         // windows of up to copy + 1 rows (slots x (max(mtp, copy) + 1) <= 288); the
                                         // widths are 4, 8, 16, 32 rows (3, 7, 15, 31 drafts: a step of 33 rows reads
                                         // the K8 weights twice, README "Wide copy windows")
    // Wide copy windows (lever 15, with copy >= 16): a copy that kept all of a window of 15+ drafts may take a window of
    // 64 or 128 rows (this value at most: 0 off, 64, 128) when the copy's expected length (a survival model of the copy
    // runs seen so far) gives the round more tokens per ms. Decode-form rows, so the tokens never change (option).
    int copy_wide = 0;
    int head_screen = 0;                 // with head8: decode rows through the NVFP4 head screen, at most this many ids
                                         // rescored per row (head_screen.h; option, default off; the K8 head in mapped host memory)
    bool cache = true;                   // the conversation cache (false: every request reads from position 0)
    int snapshots = 2;                   // with cache: state snapshots per slot (0..8; 28.4 MB each; README "Conversation cache")
    int snap_stride = 0;                 // with cache: also a snapshot every this many tokens of a read and one where a prompt
                                         // leaves the slot's cached tokens (0 off; 8,192: at whole chunks, README "Snapshots along long reads")
    int slot_keep = -1;                  // with cache: a takeover of an idle conversation's slot must reuse more than this many
                                         // times the tokens it drops of it (slot_pick.h; 0: the earlier rule, most reuse,
                                         // and no copies of other slots' snapshots; < 0: NIBBLER_NANO_SLOT_PICK, else 4)
    // ThinkControl (engine_api.h): the engine ends the thinking itself (wrap-up at the budget, close at a loop or at </s>
    // inside it) in the same pass, its ids fed as the next rows. false (or NIBBLER_THINK_CONTROL=0): the server cancels
    // and sends a second pass with the whole conversation again (engine.cpp: a slot that ran past the cut re-reads it).
    bool think_control = true;
    // max_context is fitted at start: when weights, caches, snapshots and work memory do not fit the free GPU memory
    // less 0.5 GiB, the largest context below that fits (a multiple of 4,096, at least 8,192) with a line on stdout;
    // status().n_ctx is the context in effect. The free GPU memory (ctx_fit.h): on unified memory (Linux, the DGX
    // Spark) MemAvailable less the pinned host memory the load takes (one pool there) and 4 GiB more kept free, and
    // weights that do not fit with a context of 8,192 are an error; elsewhere what cudaMemGetInfo and the share have free.
    bool ctx_strict = false;             // a context that does not fit is an error instead of a smaller one, also where
                                         // none of 8,192 fits (server --ctx-strict: clients set up for a fixed length)
    uint64_t test_gpu_free = 0;          // tests: the free GPU memory to fit into (0: measured)
    // Tests: called on the launch thread with each request's drafts of a round (generated: its tokens so far, so draft
    // k stands for token generated + k); may rewrite them.
    std::function<void(SlotId request, int32_t generated, std::span<int32_t> drafts)> test_drafts;
    // Tests: with mtp_auto, called on the launch thread once per round and request before its drafts (generated: its
    // tokens so far); >= 0: the drafts it gets and feeds this round (at most mtp; a copy window still wins), < 0: the
    // policy decides.
    std::function<int(SlotId request, int32_t generated)> test_depth;
    // Tests: with copy, called before the lookup with room for the window's drafts (draft k stands for token
    // generated + k); returns how many it wrote instead of the lookup (0: no copy window this round), < 0: the lookup.
    // The window policy (width, powers of two, the MTP draft's agreement) still applies.
    std::function<int(SlotId request, int32_t generated, std::span<int32_t> drafts)> test_copy;
    // Tests: a request with ThinkControl starts inside the thinking, as if the model had written [THINK] first (a
    // truncated model never writes it).
    bool test_think_open = false;
};

Result<std::unique_ptr<Engine>> open_engine(const EngineOptions& options);
// Whether prompt_a8 2's group products take the TMA-fed tiles in this process (EngineOptions::k8_tma, else
// NIBBLER_K8_TMA; false also where the driver has no tensor-map encoder): for the server's start line.
bool k8_tma_enabled();
// From the server's settings: model_dir, max_context, prompt_chunk, slots, snap_stride; the other settings are the
// Qwen engine's and do not apply.
Result<std::unique_ptr<Engine>> open_engine(const Settings& settings);

}  // namespace fp4::nano
