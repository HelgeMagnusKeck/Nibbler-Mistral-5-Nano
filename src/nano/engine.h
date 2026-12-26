// engine.h - fp4::Engine (src/server/engine_api.h) on the Nano forward pass with N slots: a launch thread loads the
// model, then runs rounds - one prompt chunk of one reading slot (with lever 78 also the whole rests of other short
// reads, packed into it), and one decode step for all writing slots, one token each (greedy on the device, sampled on
// the host, sample.h). A request's tokens are those it gets alone. The Sink callbacks run on that thread, cancel is
// latched at round boundaries, a status snapshot is published after every round. Text only, no routes; thinking
// control (ThinkControl).
// Option mtp: each decode step becomes an MTP round (generate.h): the head drafts, the trunk verifies them in one
// window per slot, a slot keeps its drafts while they equal the tokens it chooses - the same tokens as without.
// Option copy: where the text so far (prompt and written tokens) ends with tokens it held before, a slot's window
// takes the tokens that followed them there as drafts, up to `copy` of them (rewrites and edits repeat their prompt).
// The same acceptance as MTP's, so the tokens never change; only the speed does. A request's RequestSpec::prediction
// (OpenAI's `prediction` field) joins the copied text after the prompt: an edit can copy a file the prompt never held.
// Copy views (levers 83-85, copy_views.h): the prompt's text without read tools' line numbers, as a JSON string and
// behind patch line prefixes, a lookup of their own beside the slot's text, so a reply that writes the prompt's file in
// another form than it was shown copies too. Copy corpus (lever 75, option copy_corpus_mib, copy_corpus.h): what
// earlier requests wrote, one more source shared by all slots (a retry, the same task sent again).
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
// replaces the slot's lowest other tail (by position), else a point other than that guard and the newest entry (by
// the spread rule). Every prompt row is read in the prompt form, so the
// reused part has the bits of a fresh read and the tokens are the same; Finish::cached_tokens, Progress::cached and
// SlotStatus::reused report it. Exact repeats (option repeat): a read keeps its last row's head input and the GDP inputs
// of its last 2 rows; a request whose prompt is exactly the tokens such a read ended with, in a slot that still holds
// them, gets its first token from the head over that row (the slot back at the end from the tail and the 2 rows
// replayed on the GDP states, or still there) instead of reading the tail again: the same logits, bit for bit.
// Read ahead (option read_ahead, lever 53, README "Read ahead"): after a reply that had its thinking and ended without
// a call, the engine, once idle, reads the prompt's end and the reply in the form a client that drops the thinking
// sends it back (read_ahead.h), in pieces, from the reply's tail snapshot: in the reply's own slot when the prompt
// shows such a client (earlier replies sent back without their thinking), else (a first reply) into an empty slot from
// a copy of that snapshot, leaving the reply as written for a client that sends it back so. That client's next turn
// goes on from there. A request that comes stops it after the piece in flight.
// Disk store (option kv_disk_dir, lever 65, disk_store.h): the engine's end writes the idle conversations to files, a
// later engine reads one back into a slot when a request goes on from it further than from anything the slots hold.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/nano/ctx_fit.h"
#include "src/server/engine_api.h"

namespace fp4::text {
class Tokenizer;
}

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
    bool router8 = false;                // with trunk8: the routers as K8 too, and with prompt_a8 2 prompt chunks run them and
                                         // latent down on int8 rows (weights.h, forward.h short8; option, default off)
    bool head8 = false;                  // the output head as K8
    unsigned trunk4 = 0;                 // weights.h kT4* groups of block linears as NVFP4 (option, default off; before trunk8)
    uint64_t trunk4_skip = 0;            // trunk4: blocks left out (bit b = block b; weights.h parse_blocks)
    std::string trunk4_file;             // trunk4: calibrated side file (weights.h PlanOptions::trunk4_file), empty: rounded at load
    int prompt_a8 = 0;                   // with trunk8: prompt chunks' K8 linears on int8 rows (forward.h; 1 row scales, 2 per 32 values)
    bool prompt_moe4 = false;            // prompt chunks' routed experts on two-term FP4 rows (forward.h; option, default off)
    bool kv8 = false;                    // attention K|V caches in the trained FP8 form (forward.h; option, default off)
    bool prompt_dsa8 = false;            // with kv8: prompt chunks' attention on 8-bit tensor cores (forward.h; option, default off)
    bool moe_sparse = false;             // routed experts' w2 over the hidden units in use (forward.h; option, default off)
    bool expert_s2 = true;               // with moe_sparse: the routed experts' scales as 2-bit steps (weights.h PlanOptions::
                                         // expert_s2, lever 61: the same bits, 4.6 GiB less, faster expert products); false: E4M3
    uint64_t experts_host = 0;           // with moe_sparse and expert_s2: bytes of the least chosen routed experts' codes in
                                         // pinned mapped host memory (weights.h PlanOptions::experts_host, lever 58; option, 0 off)
    uint64_t experts_cache = 0;          // with experts_host, for a graphics card that does not hold the experts: bytes of GPU
                                         // memory for copies of the host experts in use (weights.h PlanOptions::
                                         // experts_cache, lever 60: the same bits; option, 0 off)
    bool prompt_t4x2 = false;            // with trunk4: prompt chunks' NVFP4 block linears on two-term FP4 rows (forward.h; option, default off)
    bool prompt_gdpc = false;            // prompt chunks' GDP cores in chunks of 16 tokens on tensor cores (forward.h; option, default off)
    int mtp = 0;                        // MTP draft tokens per round (0..3; option, default off)
    // with mtp: the drafts per round and slot (0 .. mtp) chosen from each draft's own probability under the head
    // (lever 56: acceptance tables by probability, learned during the run, against the measured costs of a deeper draft
    // pass and a verify row at the recent rate of tokens per ms; README "Draft depth by the drafts' probability"). The
    // copy windows are chosen as with mtp 1. Tokens unchanged (option, default off)
    bool mtp_auto = false;
    // with mtp: the drafts of sampled requests (temperature > 0) drawn from the head's own distribution and kept or
    // refused against the model's (lever 18, README "Sampled drafts"; sample.h DraftQ). The text is distributed exactly
    // as without drafts, and more drafts are kept, but a fixed seed gives another text than with the option off, and one
    // that depends on where the drafts lay (option, default off). Greedy requests: the same tokens as ever.
    bool mtp_sample = false;
    int mtp_hot = 0;                     // with mtp: drafts over this many hot ids (forward.h; 0 = the whole head)
    int copy = 0;                        // copy drafts per round and slot at most (0 off, 2..32; option, default off):
                                         // windows of up to copy + 1 rows (slots x (max(mtp, copy) + 1) <= 288); the
                                         // widths are 4, 8, 16, 32 rows (3, 7, 15, 31 drafts: a step of 33 rows reads
                                         // the K8 weights twice, README "Wide copy windows")
    // Wide copy windows (lever 15, with copy >= 16): a copy that kept all of a window of 15+ drafts may take a window of
    // 64 or 128 rows (this value at most: 0 off, 64, 128) when the copy's expected length (a survival model of the copy
    // runs seen so far) gives the round more tokens per ms. Decode-form rows, so the tokens never change (option).
    int copy_wide = 0;
    // Copy views (levers 83-85, with copy): submit() makes the prompt's views (copy_views.h) with this tokenizer, on
    // the caller's thread; it must outlive the engine. Null: no views. NIBBLER_NANO_COPY_VIEWS picks them (0: none).
    const text::Tokenizer* tokenizer = nullptr;
    // Copy corpus (lever 75, with copy; option, default off): MiB of host memory (0 off, 1..4096) for what finished
    // requests wrote, each behind its prompt's new tail (copy_corpus.h), one more copy source for every request. A
    // timing side channel between users (a request whose text goes on like another's runs faster): requests with a
    // cache_salt neither add nor read; cache_prompt false requests read and add nothing. Tokens unchanged.
    int copy_corpus_mib = 0;
    int head_screen = 0;                // with head8: decode rows through the NVFP4 head screen, at most this many ids
                                         // rescored per row (head_screen.h; option, default off; the K8 head in mapped host memory)
    bool cache = true;                   // the conversation cache (false: every request reads from position 0)
    int snapshots = 2;                   // with cache: state snapshots per slot (0..8; 28.4 MB each; README "Conversation cache")
    int snap_stride = 0;                 // with cache: also a snapshot every this many tokens of a read and one where a prompt
                                         // leaves the slot's cached tokens (0 off; 8,192: at whole chunks, README "Snapshots along long reads")
    // with cache: exact repeats answered from the read's kept last row (README "Exact repeats"; 2.37 MB per slot, the
    // same tokens and bits): 1 on, 0 off; -1: NIBBLER_NANO_REPEAT decides (on unless "0")
    int repeat = -1;
    // Which reading slot's chunk a round runs (lever 54, README "Read order"): 1 the fewest rows left first, aged by the
    // rows read for others while it waits, with one leader per shared prefix (a request that shares a long prefix with
    // a read in progress waits for it and resumes from the snapshot taken where they part); 0 round robin (the earlier
    // order); -1: NIBBLER_NANO_READ_ORDER decides (0 with "rr", else 1). The same tokens either way.
    int read_order = -1;
    // Lever 78 (README "Prompts of several slots in one pass"): the round's chunk also reads the whole rests of other
    // short prompts (text only) in the same pass while that gives earlier first tokens by the chunk costs; every row
    // keeps the bits it has read alone, so the tokens never change. 1 on (up to a chunk's rows), 0 off, 2 and more: on
    // with at most this many rows in a packed chunk; -1: NIBBLER_NANO_PACK decides (the same values; unset: 1).
    int pack = -1;
    // Lever 53, read ahead (README "Read ahead"; with cache and snapshots): 1 on, 0 off, -1: NIBBLER_NANO_READ_AHEAD
    // decides (on unless "0"). It starts read_ahead_ms after the last request ended (a client that sends its next
    // request at once, a script or an agent, never waits for it) and reads read_ahead_piece rows per round (a request
    // that comes waits at most for the piece in flight). The same tokens either way.
    int read_ahead = -1;
    int read_ahead_ms = 300;
    int read_ahead_piece = 256;
    // Tests: called when a request ends (written: its tokens), in place of the thinking rule (read_ahead.h): true with
    // the ids a read ahead appends to the prompt in `form`, false: none.
    std::function<bool(SlotId request, std::span<const int32_t> written, std::vector<int32_t>& form)> test_ahead;
    // Tests: called on the launch thread after each piece of a read ahead (rows read so far of how many).
    std::function<void(int done, int total)> test_ahead_piece;
    int slot_keep = -1;                 // with cache: a takeover of an idle conversation's slot must reuse more than this many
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
    // Levers 20 / 33 (README "One cache pool shared by all slots"; server --kv-pool): the caches are one pool for all
    // slots instead of max_context rows each. The memory the fixed caches would take (the fit's budget less weights and
    // work memory) becomes the pool; max_context is what one request may hold (n_ctx: at most what the pool holds), so a
    // long request takes what short ones leave and more slots fit. A request's prompt is given memory when it gets its
    // slot (else it waits in the queue), its reply as it writes; when the pool is full, idle conversations give theirs
    // back (least recently used first), and a reply that finds none left ends with finish reason length. The same
    // tokens otherwise. Option, default off.
    bool kv_pool = false;
    // Lever 31 (README "Conversations shared by all slots"), part of kv_pool with cache and snapshots: more conversations
    // than slots are kept (at most slots x snapshots more, in the same pool and snapshot memory), any slot goes on with
    // any of them, and a request that starts with another conversation's tokens shares its cache rows instead of copying
    // them. 0: one conversation per slot, as without the pool. < 0: NIBBLER_NANO_KV_SHARE (0 as 0), else on. Off with
    // slot_keep 0 (the earlier slot choice).
    int kv_share = -1;
    // Lever 65 (README "Conversations kept across a restart"; server --kv-disk-dir, --kv-disk-gib): a folder where the
    // engine's end writes the conversations its slots hold and the next engine reads one back from when a request goes
    // on from it; the same tokens as without the restart. Empty: off, the default (it stores what users wrote). With
    // cache only. kv_disk_gib: the most the folder holds, the most recently used first. version: the program's version,
    // part of what a file must match (the kernels' bits may change with it).
    std::string kv_disk_dir;
    double kv_disk_gib = 8;
    std::string version;
    uint64_t test_kv_pool = 0;           // tests, with kv_pool: the pool's bytes (0: what the fit leaves)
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
    // Tests: called on the launch thread after each packed prompt chunk (lever 78) with its reads and its rows.
    std::function<void(int reads, int rows)> test_pack;
};

Result<std::unique_ptr<Engine>> open_engine(const EngineOptions& options);
// From the server's settings: model_dir, max_context, prompt_chunk, slots, snap_stride; the other settings are the
// Qwen engine's and do not apply.
Result<std::unique_ptr<Engine>> open_engine(const Settings& settings);

// What a start with these options would take and the context it would run with, without starting (the server's
// --plan): the start's own fit (engine.cpp fit_start, which run() calls too) on the checkpoint's headers and `m`, the
// memory as the fit would find it (the caller counts in `m.used` what the process holds before the fit: the CUDA
// context, the image encoder). No CUDA call, no weight read.
struct StartPlan {
    bool ok = false;              // the start would go on
    std::string error;            // else why not: the start's own message
    std::string note;             // a shortened context: the start's line ("context N does not fit ...: context M")
    int asked = 0, context = 0;   // the context asked for, the one the start takes
    int slots = 0, snapshots = 0, prompt_chunk = 0;
    uint64_t free = 0;            // the free memory the fit starts from (ctx_fit.h fit_free)
    uint64_t kept = 0;            // what the fit keeps free of it (the reserve; unified: kFitUnifiedKeep more)
    uint64_t weights = 0;         // the weights in the arena (Plan::device_bytes)
    uint64_t stage = 0;           // the load's staging, freed after the load (counted by the fit)
    uint64_t engine = 0;          // the forward pass's buffers (Forward::device_bytes); of it:
    uint64_t kv = 0;              //   the caches (context x slots x per_token; kv_pool: the pool)
    bool kv_pool = false;         // the caches are one pool (kv tokens in all: kv_tokens; one request: context)
    uint64_t kv_tokens = 0;
    uint64_t slot_state = 0;      //   the snapshots
    uint64_t prompt = 0;          //   the prompt chunk's work memory beyond a decode step's
    uint64_t per_token = 0;       // cache bytes per token and slot
    uint64_t pinned = 0;          // pinned host memory (Plan::pinned_bytes); of it the mapped tables (embedding, the
    uint64_t pinned_tables = 0;   // K8 head with the head screen, the cold experts' codes with experts_host)
    uint64_t pinned_experts = 0;  // of the tables: experts_host's cold experts' codes
    uint64_t expert_cache = 0;    // of the weights: experts_cache's copies
    uint64_t least_need = 0;      // weights, staging, buffers and `kept` of the smallest start that goes on (the
    uint64_t asked_need = 0;      // context asked for with --ctx-strict, else at most kFitMin), and of the asked one
};
Result<StartPlan> plan_start(const EngineOptions& options, const FitMemory& m);

}  // namespace fp4::nano
