// forward.h - Mistral 5 Nano on the GPU for `slots` sequences, each with its own GDP states and KV region: a slot's
// prompt rows in chunks through all 40 blocks (every linear a kern/prod product over all rows of the chunk, the GDP
// core from kern/gdp, attention from kern/dsa), and decode steps of one token for each of up to `slots`
// slots, one row each. Prompt chunks group the routed experts' rows on the device and run every expert's w1 and w2 as
// tensor-core tiles in one launch (moe_prompt.h; option moe_host: the old host-sorted path, a sync and two launches
// per expert); a decode step keeps everything on the device (moe_decode.h: the rows' (row, rank) pairs grouped by
// expert, so rows that share an expert read it once; gdp::decode; each row's slot and position read on the device)
// and is one CUDA graph per row count. Every row has the bits it has alone: a decode row alone and a decode row beside
// others agree, a prompt row whatever the chunk; and a prompt row has a decode row's bits unless prompt chunks run
// kernels of their own (the prompt-row options prompt_a8, prompt_moe4, prompt_t4x2, prompt_dsa8, and moe_sparse's w2
// tiles).
// Attention is kern/dsa's (the lightning indexer's top-2,048 past 2,048 tokens, all earlier tokens before), its caches
// per layer and slot: BF16 K|V 1,024 B + indexer key 132 B per token.
//
// Option mtp (docs/nano/07): the MTP draft head with its own KV cache per slot. draft() proposes up to `mtp` tokens per
// slot; step() with a window of W rows per slot verifies them (rows of one slot at consecutive positions, causal
// within the window); accept() keeps the first rows and rolls the rest back. The GDP layers' window (kern/gdp) stores
// no state: it stages its rows' inputs, accept() leaves the kept ones pending, and the slot's next pass replays them
// before its own rows (gdp_lazy, lever 28). The eager form instead stores the state after every row into its bank
// (W banks per slot and layer) and accept() picks one by index.
// The head's cache entry for position p is computed from (token p + 1, the trunk's h at p) as soon as token p + 1 is
// known: the trunk rows a pass or an accept() leaves are pending in mh_ until the next draft() or prompt chunk.
// Option mtp_hot (with mtp): the drafts' logits only over a hot subset of the vocabulary (hot_vocab.inc, ids ranked by
// count in the model's own answers, then by count in this repo's public text, then ascending ids), argmax over the
// subset. The head's rows of those ids are gathered once into a matrix of their own: a derived, draft-only second copy
// of mtp_hot head rows (32,768: 1/8 of the head, 0.19 GiB BF16), kept because drafting reads it instead of the whole
// head (1.5 GiB) per draft step. Verification stays on the full head, so the tokens are the same; only drafts outside
// the subset are lost. The last mtp_hot_extra of those rows are a ring for the ids the slots meet outside the ranking's
// set (their prompts, the tokens the drafts missed): a topic word the reply has written once can be drafted next time.
//
// Option copy (copy drafts, engine.cpp): a slot's window may be longer than mtp + 1 rows, up to copy + 1 (drafts the
// engine copies from the prompt or the text so far). The lazy commit stages them like any window's. In the eager form
// the GDP state banks stay mtp + 1 per slot: rows past them store no state; their GDP inputs (the fused input
// product's rows, bf16) are kept per layer, and accept() of more rows than the banks hold replays the kept rows past
// the last bank on its state (gdp::prompt, the window's bits).
//
// Conversation cache (engine.cpp): a slot's KV and indexer entries stay valid for every prefix of what it was fed, so a
// slot can go on from its own position, or from any earlier one once its recurrent state is back: snapshot() keeps
// the GDP state of all 32 layers (S and conv history, 28.4 MB) and, with mtp, the trunk's h of the last position
// (6 KiB; the head's cache below it is complete then); restore() puts them back and sets the position. Entries past
// the position are stale but never read: a row attends only to positions up to its own, written before it.
// run_snap() takes snapshots inside a chunk without cutting it: only the GDP cores run in pieces there (up to three
// launches per layer), the state copied out between them (any cut of the rows gives the state the same bits), so no
// weight is read twice. copy_rows() and copy_snap() give a slot another slot's prefix: its KV and indexer entries and
// a snapshot, so a new conversation behind the same system prompt starts from it without taking that slot.
// Option keep_end (exact repeats): a read's last chunk also keeps the head's input row of its last row and the GDP
// layers' input rows of its last 2 rows, per slot; end_restore() brings the slot back to the read's end from the
// snapshot 2 rows before it (the 2 rows replayed on the GDP states only), end_head() gives the last row's logits.
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "src/gpu/arena.h"
#include "src/kern/dsa/dsa.h"
#include "src/nano/dims.h"
#include "src/nano/kernels.h"
#include "src/nano/kv_pool.h"
#include "src/nano/moe_prompt.h"
#include "src/nano/sample_dev.h"
#include "src/nano/weights.h"

namespace fp4::gdp {
struct Layer;
}

namespace fp4::nano {

struct ForwardOptions {
    int max_chunk = 512;        // prompt rows per pass through the blocks
    int max_logit_rows = 1;     // logits are kept for the last this-many rows of a run() call (at least `slots`)
    int max_context = kTopK;    // tokens per sequence, 1 .. 2^21 (the caches are sized for it)
    int slots = 1;              // sequences (1..32): decode steps of up to this many rows
    int mtp = 0;                // MTP draft depth (0..3; the weights must have the head): windows of up to mtp + 1 rows
    int mtp_hot = 0;            // with mtp: drafts over this many hot ids (rounded up to 16; 0 = the whole head)
    // with mtp_hot: the last this-many hot rows (rounded up to 16, at most half of them) take the ids the slots meet
    // outside the hot set in place of the ranking's tail: the prompts' (hot_note()) and the tokens the drafts missed
    // (draft()'s next), first in, first out (README "Ids the slots meet"). 0: the ranking only. Drafts only.
    // NIBBLER_NANO_HOT_EXTRA=<rows> at create overrides it (A B runs of one binary).
    int mtp_hot_extra = 1024;
    // with mtp: draft() can give each draft's probability under the head (the softmax of its largest logit over the hot
    // ids, or the whole vocabulary): the draft passes' argmax also sums the row's exponentials (engine.cpp's draft depth
    // policy, lever 56). The drafts are the same either way.
    bool mtp_prob = false;
    int snapshots = 0;          // state snapshots per slot (0..8), 28.4 MB each (conversation cache)
    // Copy drafts: windows of up to copy + 1 rows per slot (0..127; 0: up to mtp + 1). Rows past mtp + 1 keep their GDP
    // inputs for accept()'s replay: [32][step rows][18528] bf16 (1.19 MB per row of a step).
    int copy = 0;
    // Rows of a decode step at most (0: slots x (max(mtp, copy) + 1)), at least max(slots, max(mtp, copy) + 1): a wide
    // copy window of one slot (lever 15) may be longer than its share of the step, so the step's buffers (logits, the
    // GDP inputs above, the screen's and the experts' work memory) are sized by this, not by slots x the widest window.
    int step_rows = 0;
    // Prompt chunks' routed experts the old way, for comparison: router choice to the host (a sync per MoE layer),
    // pairs sorted there, two products per expert, the f32 hidden [rows x 10][4096] (+671 MB at chunk 4,096).
    bool moe_host = false;
    // Prompt chunks (not decode steps, not the MTP head) run the trunk's K8 linears (trunk8; latent down and the router
    // only with router8 under form 2, short8) on int8 activation rows, kern/prod's W8A8 tiles (int8 x int8 mma): 1 = one
    // scale per row (prod8a8), 2 = a power-of-two scale per 32 values (prod8g); 0 off (README "Int8 prompt rows"). The
    // rows are quantized by kern/prod's one-pass kernel, in front of dense / shared w2 inside the squared ReLU (a8.h).
    // Prompt rows then no longer have decode's bits (every row still has the bits it has alone, whatever the chunk).
    // Work memory: [max_chunk][4096] codes and their scales.
    int prompt_a8 = 0;
    // head_screen (the weights loaded with it, head_screen.h): decode rows of slots given a margin (screen()) score every
    // id with the NVFP4 screen and rescore exactly the ids the bound cannot rule out, in batches of this many (a multiple
    // of 16; work memory: this many K8 rows, 3 KB each). A row may keep 4 batches, a step 8; more: the full head. MTP
    // drafts without mtp_hot take the screen's argmax. 0: off.
    int head_screen = 0;
    // Prompt chunks' routed experts (the trunk's MoE layers, not the MTP head's, not decode steps) on activations as two
    // NVFP4 terms: the expert weights as stored x (term 0 + term 1) on kind::mxf4nvf4 (moe_prompt.h; README "Two-term
    // FP4 prompt experts"). x rows get a unit per row, h rows the fixed unit kA4UnitH. Prompt rows then no longer have
    // decode's bits (every row still has the bits it has alone). No extra memory (the A4 rows fit the f16 buffers).
    bool prompt_moe4 = false;
    // Prompt chunks (not decode steps, not the MTP head) run the trunk's NVFP4 block linears (trunk4; all but latent
    // down, which stays K3 x f16) on activations as two NVFP4 terms: the weights as stored (K3, decode's bytes) x (term
    // 0 + term 1) on kind::mxf4nvf4 (kern/prod prod_a4_rows; README "Two-term FP4 prompt rows on the NVFP4 trunk"),
    // instead of K3 x f16 rows. A unit per row (amax / 2,688), the rows quantized by kern/prod's pass, in front of a
    // dense / shared w2 inside the squared ReLU (a8.h sqrelu_a4). Nothing changes without trunk4. Prompt rows then no
    // longer have decode's bits (every row still has the bits it has alone). Work memory: [max_chunk] A4 rows of 4,096
    // values (4,608 bytes) and units; a w2's rows go to bmid_.
    bool prompt_t4x2 = false;
    // Prompt chunks' GDP cores (not decode steps) in chunks of 16 tokens on tensor cores (kern/gdp prompt_chunked; README
    // "GDP cores in chunks") instead of decode's scan: sequences of gdpc_rows (513) rows and more in a core launch (a
    // piece cut by a snapshot point is a launch of its own), shorter ones stay the scan. The outputs and the state then
    // no longer have decode's bits (f16 operands, f32 sums and state), and they depend on where the read is cut (each
    // launch's chunks start at its first row): a resumed read is close to a cold one, not equal to it. No memory.
    // Option, default off.
    bool prompt_gdpc = false;
    // K|V of every attention layer (the MTP head's too) in the model's trained FP8 form (params.json dsa.fp8_kv_cache,
    // kern/dsa KvFmt::fp8): 528 instead of 1,024 bytes per layer and token, so more context fits. Option, default off.
    bool kv8 = false;
    // Prompt chunks' attention (the MTP head's too; not decode steps) on 8-bit tensor cores: the cached FP8 codes of K and
    // V as they are, queries and softmax weights rounded to e4m3 (kern/dsa Layer::att8; README "Prompt attention in 8
    // bits"). Only with kv8. Prompt rows then no longer have decode's bits (every row still has the bits it has alone).
    // No extra memory.
    bool prompt_dsa8 = false;
    // Routed experts' w2 over the hidden units in use only (moe_sparse.h; the weights loaded with PlanOptions::
    // moe_sparse): about 88 % of h is exactly zero after the squared ReLU, so a pair reads about 12 % of w2's codes.
    // Prompt chunks and decode steps alike (w1 stays tensor-core tiles; with prompt_moe4 the prompt's w1 runs on A4
    // rows of x and writes h as A4 rows, and w2 runs on them over the unit-major codes: the bits of prompt_moe4's
    // fused kernel; Forward::w2a4 false: f16 h and f16 w2 tiles).
    // Not the bits of the fragment-order products, and prompt rows no longer have decode's bits (lever 89, README
    // "Prompt and decode rows with moe_sparse"): a decode pair's units are summed in 8 fixed f32 chains and a tree
    // (moe_sparse.h experts_w2_sparse_parts), a prompt chunk's in f16 (or A4) tensor-core tiles over every unit
    // (experts_w2_units16 / _units_a4), other sums of the same products, so a few of a layer's bf16 outputs round
    // differently. Within each form every row still has the bits it has alone (a decode row beside others or in a
    // window of any width, a prompt row in any chunk). Option, default off.
    bool moe_sparse = false;
    // Exact repeats (engine.cpp, README "Exact repeats"): run_snap(..., keep_end) keeps per slot the head's input row
    // of the run's last row (bf16 [3072]) and, when the run's last chunk has 2 rows or more, the GDP layers' input rows
    // of its last 2 rows (bf16 [32][2][18528], the values the GDP core reads): 2.37 MB per slot.
    bool keep_end = false;
    // Levers 20 / 33 (kv_pool.h, README "One cache pool shared by all slots"): the attention caches as reserved
    // addresses, [layers][slots][max_context] rows as before, with kv_pool_bytes of physical memory (whole
    // KvPool::kChunk chunks) mapped under a slot's rows by kv_grow and given back by kv_shrink. max_context is then the
    // most one request can hold, not every slot's share. A row past a slot's kv_room is refused (no pass writes or
    // reads rows without memory). The same kernels on the same rows: the same bits. Option, default off.
    bool kv_pool = false;
    uint64_t kv_pool_bytes = 0;
    // Lever 31 (README "Conversations shared by all slots"), with kv_pool: holders of a conversation beside the slots,
    // numbered from `slots` on. A holder has a place of its own in the pool's addresses and `snapshots` snapshot entries;
    // the entries' memory is the slots' (slots x snapshots), one pool for all, an entry of several holders kept once.
    int shelves = 0;
};

// Probe::input kinds: the distinct inputs of the block linears (a fused product's tensors share one), as the trunk4
// calibration (tests/nano/hess.cpp, tools/w4cal/nano_w4cal.py) names them.
enum InKind : int { kInGdp, kInGdpWo, kInDsa, kInDsaWo, kInDenseW1, kInDenseW2, kInShW1, kInShW2, kInLatDown, kInLatUp, kInKinds };
inline constexpr const char* kInNames[kInKinds] = {"gdp_in", "gdp_wo", "dsa_in", "dsa_wo", "dense_w1", "dense_w2", "sh_w1", "sh_w2",
                                                   "lat_down", "lat_up"};

// What a test can look at while run() works (device pointers, valid during the call).
struct Probe {
    // Calibration statistics: the BF16 rows x [n][K] (row stride ld, device) a block linear reads, just before its
    // product: kind (InKind), the index its tensors carry (layers.<layer>.). Called without a sync, the callback puts
    // its own work on stream(). Not the MTP head's; dense / shared w2 only while that w2 reads BF16 rows (not trunk4,
    // not prompt_a8). Decode steps run without their graph while it is set.
    std::function<void(int kind, int layer, int n, const uint16_t* x, int ld, int K)> input;
    // After the embedding (sublayer -1) and after each sublayer's write (sublayer = its pattern index, mixer or FFN):
    // the streams R [n][3][3072] BF16 of rows p0 .. p0+n-1.
    std::function<void(int sublayer, int p0, int n, const uint16_t* R)> streams;
    // What a sublayer wrote, f32 rows [n][3072] before the write's BF16 rounding: u1 (mixer y, dense FFN out, MoE
    // routed) and u2 (MoE shared, else null); the write adds bf16(u1) + bf16(u2).
    std::function<void(int sublayer, int p0, int n, const float* u1, const float* u2)> output;
    // After the final read: h [n][3072] BF16.
    std::function<void(int p0, int n, const uint16_t* h)> hidden;
    // Router choices of each MoE layer (index = Block::moe; host memory): ids [n][10], weights [n][10].
    std::function<void(int moe, int p0, int n, const int32_t* ids, const float* wts)> router;
    // Decode steps: the routed experts' hidden rows after the activation, f16 [pairs][4096] in the grouping's order
    // (device; with moe_grouped), for statistics.
    std::function<void(int moe, int npairs, const uint16_t* h)> expert_h;
};

// Sampled drafts (EngineOptions::mtp_sample, lever 18) for Forward::draft(). Per slot of the call: T <= 0: the head's
// first choice, as without this; else the head's candidates (every logit >= max + rel, found on the GPU in the draft's
// own stream, into cand: a row per slot) go to `token`, which draws draft k of slots[i] from them. A row with more
// candidates than kCandCap gives its first choice, and `token` is not called.
struct DraftPick {
    CandBuffers& cand;
    std::span<const float> T, rel;
    std::function<int32_t(int i, int k, std::span<const float> vals, std::span<const int32_t> ids, float max)> token;
};

class Forward {
public:
    // Device bytes create() takes from the arena for these options.
    static size_t device_bytes(const ForwardOptions& o);
    // Attention cache bytes per token of one slot (KV + indexer keys of every attention layer, the MTP head's too).
    static size_t cache_bytes_per_token(const ForwardOptions& o);
    // kv_pool: the caches' layout as the pool maps it (KvPool::chunks_for, capacity: what one request can hold).
    static KvPool::Layout kv_layout(const ForwardOptions& o);
    static Result<std::unique_ptr<Forward>> create(const Weights& w, gpu::Arena& arena, const ForwardOptions& o, cudaStream_t s);
    ~Forward();
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;

    int slots() const noexcept { return o_.slots; }
    // Starts a new sequence in `slot`: zero GDP states, empty KV region.
    Result<void> reset(int slot);
    Result<void> reset() { return reset(0); }
    // Feeds `slot` the ids at positions pos(slot) .. + n - 1 and keeps the logits of the last min(logit_rows, n) rows
    // (0: none, no head; n == 1 is a decode step, which always has them).
    // One id: a decode step of that slot alone.
    Result<void> run(int slot, std::span<const int32_t> ids, int logit_rows = 1);
    Result<void> run(std::span<const int32_t> ids, int logit_rows = 1) { return run(0, ids, logit_rows); }
    // The engine's prompt reads: run() with every row in the prompt form, also a single one (run() reads one id as a
    // decode step, which the tools and tests that step with it expect; with prompt_a8, prompt_moe4, prompt_t4x2,
    // prompt_dsa8 or moe_sparse a decode row has other bits than a prompt row, and a cached read must have a cold read's), that also
    // keeps `slot`'s state after the first `at` of the ids (1 .. ids.size() - 1) in its snapshot k (the conversation cache below),
    // taken inside the chunk that holds that row: the chunks and their bits are those of run(). snap_pos(slot, k) is
    // pos + at once the run succeeded, -1 if it failed on the GPU (the entry's old content is gone; positions are set only
    // after the whole run). Several points: ascending `at`, distinct entries, at most kSnapsInChunk inside one chunk (a
    // point on a boundary of the run's chunks is a snapshot() between them), all checked before anything runs: a
    // refusal leaves the slot, its position and its entries as they were.
    struct SnapAt {
        int k = -1;
        int at = 0;
    };
    static constexpr int kSnapsInChunk = 2;
    // keep_end (with the option keep_end and logit rows): the run's last chunk keeps what end_restore() and end_head()
    // need (below); end_at(slot) is the slot's position after the run once it succeeded.
    Result<void> run_snap(int slot, std::span<const int32_t> ids, int logit_rows, std::span<const SnapAt> at, bool keep_end = false);
    Result<void> run_snap(int slot, std::span<const int32_t> ids, int logit_rows, int k, int at) {
        const SnapAt a{k, at};
        return run_snap(slot, ids, logit_rows, std::span<const SnapAt>(&a, 1));
    }
    // Lever 78 (src/nano README "Prompts of several slots in one pass"): run_snap of several slots at once, their rows
    // one piece after the other in one prompt chunk, so the weights are read once for all of them. Each piece is what
    // run_snap(slot, ids, logit_rows, at, keep_end) gives with the piece in one chunk, bit for bit: every product, the
    // routed experts and the head treat a row alone whatever rows share its chunk, the GDP cores run one sequence per
    // piece (its in-chunk points cut only its own sequence), kern/dsa's prompt launches take one piece's rows each.
    // Pieces: distinct slots, at most max_chunk rows in all, no pictures (media_rows null), the whole model, no probe;
    // each piece's points inside it (at most kSnapsInChunk). Logits rows in piece order, each piece's last logit_rows
    // rows. Everything is checked before anything runs: a refusal leaves every slot, position and entry as it was.
    struct Piece {
        int slot = -1;
        std::span<const int32_t> ids;
        int logit_rows = 0;
        std::span<const SnapAt> at;
        bool keep_end = false;
    };
    Result<void> run_packed(std::span<const Piece> pieces);
    // Exact repeats (option keep_end). end_at: where the slot's last run_snap with keep_end ended (its last row's head
    // input kept), -1: none (or that run failed). end_rows: the position of the first of the 2 rows whose GDP inputs
    // were kept (end_at - 2), -1: none (a last chunk of one row). end_restore: restore(slot, k) of the snapshot at
    // end_rows, then the 2 kept rows through every GDP layer's core (kern/gdp's prompt kernel, the state's bits of the
    // run: f32 and bf16 rows read alike, any cut of the rows gives the same state), with mtp the kept row as the head's
    // pending row: the slot as the run left it, at end_at. The caller guarantees the slot's cache entries below end_at
    // are still those of the run's tokens. end_head: the output head over the kept row into logits row 0
    // (logit_rows() 1), the logits of the run's last row, bit for bit; the slot must be at end_at.
    static constexpr int kEndRows = 2;
    int end_at(int slot) const noexcept { return end_at_.empty() ? -1 : end_at_[static_cast<size_t>(slot)]; }
    int end_rows(int slot) const noexcept { return end_rows_.empty() ? -1 : end_rows_[static_cast<size_t>(slot)]; }
    Result<void> end_restore(int slot, int k);
    Result<void> end_head(int slot);
    // One token for each of `slots` (distinct): row r is slots[r] fed ids[r]; logits row r is its next token's. A
    // graph per row count when `graphs` and no probe is set.
    Result<void> step(std::span<const int> slots, std::span<const int32_t> ids) { return step(slots, ids, 1); }
    // `window` tokens for each slot (1 .. max_window()): rows i window + j are slots[i] fed ids[i window + j] at pos + j;
    // logits row i window + j is the token after it. window > 1: the slots' positions advance by window, and
    // accept() must follow for each slot before its next pass.
    Result<void> step(std::span<const int> slots, std::span<const int32_t> ids, int window);
    // A window of its own per slot (windows[i] rows for slots[i], 1 .. max_window(); the slots' rows one after the
    // other). Any window > 1: every slot of the step must accept() before its next pass.
    Result<void> step(std::span<const int> slots, std::span<const int32_t> ids, std::span<const int> windows);
    // After a windowed step: `slot` keeps its first `keep` rows (1 .. its window); the rest are forgotten. Past the
    // mtp + 1 state banks the GDP state is replayed over the kept rows (option copy; one sync).
    Result<void> accept(int slot, int keep);
    int max_window() const noexcept { return wmax_; }
    // MTP: up to `depth` draft tokens for each slot (0 .. mtp; 0 only brings the head's cache up to date), greedy from
    // the head's logits: out[i depth + k] for slots[i]. next[i]: slots[i]'s token not yet fed (the one the trunk's last
    // row chose). Leaves the logits of the last draft pass, not the trunk's (with mtp_hot: [rows][hot ids]).
    // prob (with the option mtp_prob, else left alone): prob[i depth + k] the head's probability of draft k. more: once
    // every slot's draft k (0-based) of a pass is in out (and prob), called in slot order: whether slots[i], whose draft k
    // has probability p (1 without mtp_prob), gets draft k + 1 (a deeper pass runs only the slots that go on: fewer
    // rows); made[i]: the drafts slots[i] got (depth when `more` is empty). pick: sampled drafts (DraftPick).
    Result<void> draft(std::span<const int> slots, std::span<const int32_t> next, int depth, std::span<int32_t> out,
                       std::span<float> prob = {}, const std::function<bool(int i, int k, float p)>& more = {}, std::span<int> made = {},
                       const DraftPick* pick = nullptr);
    int mtp() const noexcept { return o_.mtp; }
    // Conversation cache. snapshot: `slot`'s state at pos(slot) into its snapshot k (not inside a windowed step; with
    // mtp the head's pending rows but the last go through the head first). restore: `slot` goes on from snapshot k's
    // position (the caller guarantees the slot was fed the same tokens up to there). snap_pos: -1 when empty.
    Result<void> snapshot(int slot, int k);
    Result<void> restore(int slot, int k);
    // Another slot's prefix for `dst` (not inside a windowed step): copy_rows copies `src`'s KV and indexer entries of
    // positions 0 .. n - 1 of every attention layer (the MTP head's too) over dst's (n x cache_bytes_per_token, about 10
    // KB a token), copy_snap src's snapshot ks into dst's entry kd (28.4 MB) with its position; restore(dst, kd) then
    // goes on from there. The caller guarantees that src's entries below the snapshot's position are still those of
    // the snapshot's tokens (a slot only writes at and past its position). Stream-ordered, no sync (restore syncs).
    // A windowed step dst never accepted is dropped. With shelves src may be any holder; copy_snap copies nothing (both
    // hold the entry), and copy_rows leaves the chunks alone that dst shares with src (kv_copies: whether the others
    // dst has are its own).
    Result<void> copy_rows(int src, int dst, int n);
    Result<void> copy_snap(int src, int ks, int dst, int kd);
    // A slot's conversation to and from pinned host memory (the disk store, lever 65; not inside a windowed step). They
    // start copies on the pass's stream; sync() ends them, and the host memory stays as it is until then. settle: the
    // slot's pending GDP rows and, but for the last, its pending MTP rows into the state and the head's cache (as
    // snapshot() does first), so the rows below pos() and the slot's own state are complete. rows_*: the cache rows of
    // positions from .. from + n - 1 of every attention layer, a layer after the other, each K|V, indexer keys, key
    // scales with room for `stride` rows (cache_bytes_per_token x stride in all; saving zeroes the rest). state_*:
    // snapshot_bytes, of entry k or (k < 0) of the slot itself, which stands at `pos` afterwards.
    Result<void> settle(int slot);
    Result<void> rows_to_host(int slot, int from, int n, int stride, uint8_t* host) { return rows_host(slot, from, n, stride, host, true); }
    Result<void> rows_from_host(int slot, int from, int n, int stride, uint8_t* host) { return rows_host(slot, from, n, stride, host, false); }
    Result<void> state_to_host(int slot, int k, uint8_t* host);
    Result<void> state_from_host(int slot, int k, int pos, const uint8_t* host);
    Result<void> sync();
    int snapshots() const noexcept { return o_.snapshots; }
    // experts_cache (lever 60): the experts used and brought since the start; waits for the stream. All 0 without it.
    Result<k::ExpertCacheCounts> expert_cache_counts() const;
    int snap_pos(int slot, int k) const noexcept { return snap_pos_[static_cast<size_t>(slot * o_.snapshots + k)]; }
    // The entry's bytes on the device (snapshot_bytes(): the 32 GDP states, then the MTP head's h), for tests.
    const uint8_t* snap_data(int slot, int k) const noexcept { return snap_entry(slot, k); }
    void drop_snap(int slot, int k) noexcept {
        snap_hide(slot, k);
        snap_release(slot, k);
    }
    // Shelves (lever 31; without them holders() is the slots and nothing below changes). A holder's entry has memory
    // only while it holds a snapshot: snap_own gives entry k of `slot` memory no other holder has and leaves it empty,
    // to be written; false when all of it is held. snap_mem: which memory the entry has (-1: none), so forks' common
    // snapshots can be told; snap_free: how many are held by nobody.
    int holders() const noexcept { return o_.slots + o_.shelves; }
    bool snap_own(int slot, int k) noexcept;
    int snap_mem(int h, int k) const noexcept { return snap_pos(h, k) < 0 ? -1 : snap_mem_[static_cast<size_t>(h * o_.snapshots + k)]; }
    int snap_free() const noexcept { return static_cast<int>(snap_free_.size()); }
    // Exchanges the conversations of a slot (not inside a windowed step) and a shelf: their places and entries. The
    // slot's own state goes: a restore, reset or state_from_host must follow before its next pass.
    Result<void> exchange(int slot, int shelf);
    // The cache memory of an empty holder and another's that is to be given up, exchanged (no unmap, no map).
    void exchange_rows(int a, int b) noexcept { std::swap(place_[static_cast<size_t>(a)], place_[static_cast<size_t>(b)]); }
    // Counts every write and drop of the entry (snapshot(), run_snap's points, copy_snap, drop_snap): equal counts, the
    // same content (exact repeats keep the snapshot their kept rows start from).
    uint32_t snap_gen(int slot, int k) const noexcept { return snap_gen_[static_cast<size_t>(slot * o_.snapshots + k)]; }
    // Bytes of one snapshot (GDP state of every layer, plus the MTP head's h with mtp).
    static size_t snapshot_bytes(const ForwardOptions& o);
    int mtp_hot() const noexcept { return static_cast<int>(hot_ids_.size()); }   // hot ids of the drafts (0: whole head)
    // mtp_hot_extra: ids outside the hot set that the drafts should be able to give from now on (a prompt's, a
    // prediction's; picture keys and ids out of range are skipped). Of a long list only the last ring / 2 distinct ones
    // (the end of a prompt is nearest the reply). Host only: the rows are gathered at the next draft().
    void hot_note(std::span<const int32_t> ids);
    // Tests: the ring's rows back to the ranking's ids (gathered at the next draft()). The counts go on (a run's totals;
    // the rows count includes these gathers).
    void hot_reset();
    // Tests: gathers what is pending, then whether the ring's rows on the device are the head's rows of its ids (bytes
    // and ids against a fresh gather; one sync, a temporary allocation).
    Result<bool> hot_check();
    int hot_ring() const noexcept { return hot_ring_n_; }   // rows of the ring (0: off)
    struct HotStats {
        long long noted = 0;     // ids put into the ring
        long long flushes = 0;   // draft() calls that gathered rows first
        long long rows = 0;      // rows gathered (16 per group)
    };
    const HotStats& hot_stats() const noexcept { return hstats_; }
    // head_screen: decode rows of `slot` are screened with this margin (>= 0) or read the full head (< 0, the default).
    // The margin must cover what the caller reads of the row: the argmax 0; the min-p sampler's candidates its floor's
    // distance below the maximum. Rows outside the margin keep the screen's values, below the row's threshold.
    void screen(int slot, float margin) { if (slot >= 0 && slot < o_.slots) margin_[static_cast<size_t>(slot)] = margin; }
    // The margin for a slot's rows: greedy on the device 0; sampled with min-p (no top-p, penalties or log-probabilities,
    // which read the whole row) T (ln(1/min_p) + 1e-3), the candidates' floor; else -1 (the full head).
    static float screen_margin(bool greedy, float temperature, float min_p, float top_p, bool whole_row) {
        if (whole_row) return -1.f;
        if (greedy) return 0.f;
        if (!(temperature > 0.f) || top_p < 1.f || !(min_p > 0.f)) return -1.f;
        // the engine's candidate floor is max + T (ln(min_p) - 1e-3) in f32: T 1e-3 + 1e-4 more covers its rounding
        const float m = temperature * (std::log(1.0f / min_p) + 2e-3f) + 1e-4f;
        return m <= 16.f ? m : -1.f;
    }
    struct ScreenStats {
        long long steps = 0, rows = 0;          // screened decode steps, their rows
        long long fallback_steps = 0, fallback_rows = 0;   // steps that read the full head, their rows
        long long over_rows = 0;                // rows with more survivors than their list holds
        long long rescored = 0;                 // ids rescored exactly
        int most = 0;                           // the most survivors of a row
    };
    const ScreenStats& screen_stats() const noexcept { return sstats_; }
    void reset_screen_stats() noexcept { sstats_ = {}; }
    // CUDA graphs captured and instantiated so far (decode steps and MTP passes), and the host time that took.
    struct GraphStats {
        long long captures = 0;
        double capture_ms = 0;
    };
    const GraphStats& graph_stats() const noexcept { return gstats_; }
    std::span<const int32_t> hot_ids() const noexcept { return hot_ids_; }   // draft logits column j is token hot_ids()[j]
    int max_context() const noexcept { return o_.max_context; }
    // kv_pool (else every slot holds max_context rows and these change nothing). kv_room: the rows of `slot` with cache
    // memory under them; a pass may write and read only below it. kv_grow: memory under rows up to `positions` (at most
    // max_context); false when the pool has too few free chunks (then nothing changed). kv_grow_chunks: the chunks that
    // would take. kv_shrink: the memory past `positions` back to the pool, after the streams finished what they had
    // queued (a sync); the rows there are gone, the slot's position must not lie past `positions`.
    // Shelves (lever 31): every holder. A grow of a holder without memory with src >= 0 is a fork: rows 0 .. n - 1 are
    // src's (at least n rows of memory there, all fed), its chunks shared as far as they go, the rest copied. kv_own:
    // whether `slot` may write from `row` on (no other holder shares those chunks; every pass checks it for its rows and
    // the row before them, which the MTP head writes again). kv_gain: the chunks the pool would have more of were these
    // holders empty.
    bool pooled() const noexcept { return pool_ != nullptr; }
    int kv_room(int slot) const noexcept { return pool_ ? pool_->extent(place_of(slot)) : o_.max_context; }
    Result<bool> kv_grow(int slot, int positions, int src = -1, int n = 0);
    size_t kv_grow_chunks(int slot, int positions, int src = -1, int n = 0) const {
        return pool_ ? pool_->grow_chunks(place_of(slot), positions, src >= 0 ? KvPool::From{place_of(src), n} : KvPool::From{}) : 0;
    }
    size_t kv_gain(std::span<const int> hs) const;
    // the most chunks an empty holder takes for `positions` rows of which `n` are a fork's (0: none)
    size_t kv_new_chunks(int positions, int n) const;
    bool kv_own(int slot, int row) const noexcept { return o_.shelves == 0 || pool_->own_from(place_of(slot), std::max(0, row)); }
    bool kv_copies(int src, int dst) const noexcept { return o_.shelves == 0 || pool_->same_shared(place_of(src), place_of(dst)); }
    Result<void> kv_shrink(int slot, int positions);
    size_t kv_chunks() const noexcept { return pool_ ? pool_->chunks() : 0; }
    size_t kv_free_chunks() const noexcept { return pool_ ? pool_->free_chunks() : 0; }
    size_t kv_shared_chunks() const noexcept { return pool_ ? pool_->shared_chunks() : 0; }
    // f32 [rows][262144], device; rows = the logit_rows of the last run().
    const float* logits() const noexcept { return logits_; }
    int logit_rows() const noexcept { return logit_rows_; }
    // argmax of each kept logits row (device kernel, host result).
    Result<void> argmax(std::span<int32_t> out);
    int pos(int slot) const noexcept { return pos_[static_cast<size_t>(slot)]; }
    int pos() const noexcept { return pos(0); }
    cudaStream_t stream() const noexcept { return s_; }
    // The streams R [rows][3][3072] BF16 of the last run()'s last chunk or step (device), for tests. After a prompt
    // chunk that took the dead end (dead_end below) only rows 0 .. kept - 1 hold final streams: those of its kept logit
    // rows; decode steps always write all.
    const uint16_t* streams() const noexcept { return R_; }

    bool graphs = true;   // decode steps through one captured CUDA graph (false: the same launches one by one)
    bool moe_fused = true;   // prompt chunks: experts' w1 and w2 in one kernel (false: two launches; the same values)
    // decode steps: the step's (row, rank) pairs grouped by expert, each expert's weights read once for all its rows
    // (false: once per pair, as before; the same values). A change drops the captured decode graphs.
    bool moe_grouped = true;
    // prompt_a8: the shared expert's w2 rows quantized inside the squared ReLU (false: bf16 rows, then kern/prod's
    // quantization; the same codes). The dense FFN's (12,288 wide, beyond that kernel) always inside.
    bool a8_fused = true;
    bool moe4 = true;   // with prompt_moe4: false runs the A16 experts instead (tests time both forms in one process)
    bool dsa8 = true;   // with prompt_dsa8: false runs the exact attention instead (tests time both forms in one process)
    // with prompt_moe4 and moe_sparse: w1 writes h as A4 rows and w2 runs on them (experts_w2_units_a4); false: h f16,
    // w2 on f16 tiles (experts_w2_units16), the form before (also NIBBLER_NANO_W2A4=0 at create, for A B runs)
    bool w2a4 = true;
    // with w2a4: w1 on 256 x 64 tiles (moe_prompt.h experts_w1_grouped_a4q wide, the same bits); false: on Qwen's
    // 128 x 32 tiles (also NIBBLER_NANO_W1WIDE=0 at create, for A B runs)
    bool w1wide = true;
    // with w1wide: a job's requantization of h runs inside the CTA's next job (lever 23, moe_prompt.h kW1Defer, the same
    // bits); false: at the job's end (also NIBBLER_NANO_W1DEFER=0 at create, for A B runs)
    bool w1defer = true;
    bool t4x2 = true;   // with prompt_t4x2: false runs the K3 x f16 rows instead (tests time both forms in one process)
    // lever 29: inside a prompt chunk the stream reads write the A4 rows of the NVFP4 products they feed (GDP and DSA
    // input, dense and shared w1) and the latent combine the int8 rows of latent up, so lin() quantizes nothing for
    // them (the same codes and scales); lever 67: where those four products are K8 under prompt_a8 2 (the App's
    // settings), the reads write their int8 group rows instead; false: lin()'s quantization passes (also
    // NIBBLER_NANO_QFUSE=0 at create)
    bool qfuse = true;
    bool qread8 = true;   // with qfuse: false leaves out lever 67's part only (tests time it in one process)
    // router8 under prompt_a8 2 (lever 24): a chunk's router and latent down on int8 group rows of the shortcut read,
    // written by that read into xs_ in place of the bf16 rows; false: K8 x bf16 rows (tests time it in one process)
    bool short8 = true;
    // with qfuse under prompt_a8 2: the GDP core and the attention write the int8 group rows of GDP wo and DSA wo (lever
    // 47's int8 twin; the same codes and scales); false: lin()'s passes for those two (tests time it in one process)
    bool qcore8 = true;
    // with qfuse under prompt_t4x2 (lever 47): the attention writes DSA wo's A4 rows when every piece of its launch runs
    // one CTA per row (the same codes, units and scales as lin()'s pass); false: lin()'s pass for DSA wo (also
    // NIBBLER_NANO_QCORE4=0 at create, for A B runs)
    bool qcore4 = true;
    // with qfuse under prompt_t4x2 (lever 47's GDP half): GDP wo's A4 rows by kern/gdp's follower beside the GDP core
    // (a4_follow: the same codes and units as lin()'s pass), core and follower captured into a graph per core launch
    // (README "GDP wo's A4 rows beside the GDP core"); not in the dead end's block; false: lin()'s pass for GDP wo
    // (also NIBBLER_NANO_QGDP4=0 / 1 at create, for A B runs). Off on Linux, as prompt_graph_rows
#ifdef _WIN32
    bool qgdp4 = true;
#else
    bool qgdp4 = false;
#endif
    // with prompt_gdpc: the least rows of a sequence that a core launch runs in chunks; 0: none (tests time both forms in
    // one process). The default is above prompt_graph_rows', so a short chunk's graph always holds the same kernels, and
    // above kEndRows, so an exact repeat's replay of a read's last rows (end_restore) runs the form the read ran them in.
    int gdpc_rows = 513;
    // Lever 94 (README "Prompt chunks as CUDA graphs"): the blocks of a prompt chunk of at most this many rows captured
    // into one graph and launched as that (the same kernels, the same bits): launched one by one on a stream, a kernel
    // starts only when the one before it has ended, and in a short chunk those gaps count. Above it nothing was gained.
    // 0: every kernel on its own. Not with a probe, the profile or moe_host. Also NIBBLER_NANO_PGRAPH=<rows> at create.
    // Off on Linux until a run on a DGX Spark confirms cluster_shape (forward.cpp): there 0.4.16 and 0.4.17 gave forced
    // tool calls of short prompts a wrong start, and none with 0 (issue #8; README "Prompt chunks as CUDA graphs")
#ifdef _WIN32
    int prompt_graph_rows = 512;
#else
    int prompt_graph_rows = 0;
#endif
    long long prompt_graph_builds = 0, prompt_graph_updates = 0;   // for tests
    // Lever 66 (README "Dead ends of prompt reads"): what no reader needs is not computed, the same bits for everything
    // read. A prompt chunk of a model with the head, without MTP and without probes: the last block runs its mixer's
    // state part for every row (GDP input product and core; DSA's K, V and indexer key caches), the rest (wo, the
    // writes, the FFN, the final read) only for the chunk's kept logit rows (none for a chunk before the prompt's last).
    // The MTP head's passes over prompt rows (mtp_chunk, the pending rows of snapshot() and mtp_pend()): only what its
    // cache keeps (the input product, the attention norm, the k | v rows of its input product, the indexer key, the
    // append), not the attention, wo, the experts or the output norm, which only a draft reads. The same for a draft's
    // first pass (lever 95): of a slot's pending rows only the last one gives a draft, the older ones fill the cache.
    // false: everything as before (also NIBBLER_NANO_DEAD_END=0 at create, for A B runs).
    bool dead_end = true;
    // lever 26: kern/dsa prompt launches get their rows' largest position + 1 as ctx_cap (the grids sized by the keys
    // there are); false: the whole context, as before (the same bits; tests time both in one process)
    bool dsa_cap = true;
    // lever 26: kern/dsa prompt launches of a chunk longer than the scratch's piece run on psc_ (the work region's dead
    // tail, many more rows per launch); false: sc_'s pieces, as before (the same bits; tests time both in one process)
    bool dsa_big = true;
    // Decode steps of 1..8 rows run each MoE FFN block (shared expert, routed branch, the stream write and the reads after
    // it) as one persistent kernel (moe_mk.h, lever 7 stage A) instead of its 15 graph kernels; the same bits. Not with a
    // probe, the profile or ablate bits, not for more rows, nor for formats the kernel does not cover (mk_ok()). Also
    // NIBBLER_NANO_MK=1/0 at create. A change takes effect at the next step (its own graphs).
    bool mk = false;
    bool mk_ok() const noexcept { return mk_ok_; }   // the loaded formats allow the persistent block
    // Decode steps' fused small kernels, bits (the same values either way; NIBBLER_NANO_FUSE=<bits> at create, for A B
    // runs): 1 the router's choice and the expert grouping in one launch (k::route_group, lever 1), 2 with moe_sparse the
    // w2 parts' sum inside the latent combine (k::moe_combine_parts, lever 3), 4 the stream reads and writes of up to
    // k::kRw8Rows rows as clusters of 8 CTAs per row (k::rw_cluster_rows, lever 2). Part of the decode graphs' key.
    int fuse = 7;
    // Timing (tests): when set, decode steps through a cached graph record timer[0] just before the graph's launch and
    // timer[1] after it on the forward stream (GPU time of the graph once the stream had work queued before it).
    cudaEvent_t timer[2] = {};
    // Lever 57: decode steps run each MoE block's routed branch (router, latent down, experts, combine, latent up) on a
    // third stream from the block's start, beside the mixer: it reads only the shortcut read (docs/nano/04 section 5).
    // A graph branch joined before the FFN write; the same kernels on the same values, so the same bits. Off: the
    // routed branch after the mixer's write, beside the shared expert. Not with moe_mk, a probe or the profile, nor
    // when a router or latent matrix is NVFP4 (linear()'s f16 scratch is shared by every NVFP4 product). Also
    // NIBBLER_NANO_SIDE=0 at create (and NIBBLER_NANO_FORK=0, which turns every branch off). Part of the graphs' key.
    bool routed_side = true;
    bool side_ok() const noexcept { return side_ok_ && s3_ != nullptr; }
    // Lever 57b (README "The routed branch of prompt chunks beside the mixer"): a prompt chunk runs each MoE block's
    // routed branch on s3_ as well: the router, its choice, latent down, the grouping and the A4 rows from the block's
    // start beside the mixer, the experts, the combine and latent up from the mixer core's end (GDP core or attention)
    // beside wo, the mixer write and the shared expert, their rows in fproj_'s part that is dead then (no memory of its
    // own); the FFN write joins it. The same kernels on the same values, so the same bits. Only in the App's form
    // (prompt_a8 2 with qfuse, prompt_moe4 with moe_sparse and w2a4, a K8 latent up); not with a probe, the profile or
    // moe_host. false: routed() after the shared expert, as before. Also NIBBLER_NANO_PSIDE=0 at create (and
    // NIBBLER_NANO_FORK=0).
    bool prompt_side = true;
    // Destroys the cached graphs (the next steps capture again): for A B runs of launch settings read at capture time
    // (kern::place::set).
    void drop_graphs();
    // Part of the decode graphs' key (0..15): steps under different tags keep graphs of their own, so that A B runs
    // of launch settings read at capture time can alternate step by step.
    unsigned graph_tag = 0;
    Probe probe;   // optional
    // Profiling (tests/nano/rows.cpp): decode steps record a CUDA event after each part of the pass, in a graph captured
    // for that step alone (not kept). part_times(): the last step's GPU time per part name, summed over the layers.
    bool profile = false;
    std::vector<std::pair<const char*, float>> part_times() const;
    // Timing only (tests): decode steps leave out parts (bit 0: the routed experts' products, 1: their rounding and
    // grouping, 2: the stream reads and writes, 3: the router product and choice, 4: the w2 parts' sum and the latent
    // combine, 5: the f16 rounding in front of the NVFP4 block linears); the values are wrong then. Bits 6..13 run a
    // kernel twice instead (the same values): 6 the f16 rounding, 7 route, 8 grouping, 9 latent rounding, 10 w2 parts,
    // 11 combine, 12 sqrelu, 13 the reads after each write, 14 the routed branch, 15 the shared expert, 16 the GDP input
    // product, 17 the experts' w1, 18 the sparse w2. Bit 19: a window's GDP layers store the state of its last banked
    // row only (what a lazy commit would save at most, lever 28; with gdp_lazy off). Bit 20: the experts' w1 without the
    // dead-unit mask (MoeW::alive; the same values, sparse w2 then lists the dead units again). A graph per value.
    int ablate = 0;
    // Lever 28 (README "GDP lazy commit"): a verify window (mtp or copy) of 2+ rows stores no GDP state. Its rows'
    // inputs are staged (bf16, inside kern/gdp's window kernel), the rows accept() keeps stay pending, and the slot's
    // next pass replays them before its own rows (a window: before its PDL wait, committing them with one store). The
    // same bits as the eager form (kern/gdp's replay is the rows' own arithmetic). Snapshots, prompt chunks and eager
    // wide windows flush pending rows first. false: the eager form, the state after each of a window's first mtp + 1
    // rows in its bank (rows past them: their inputs kept, accept() replays them with a sync). Without staging memory
    // (no mtp, no copy) always eager; a step with a window longer than step rows / slots runs eager too (wide copy
    // windows, lever 15). NIBBLER_NANO_GDP_LAZY=0 at create: off; may change between steps (the same graphs).
    bool gdp_lazy = true;
    // Weights of a slice that starts after block 0 (tests): the streams entering its first block, host BF16
    // [rows][3][3072] for the rows of the next run() (one chunk) or step(), in place of the embedding.
    const uint16_t* input_streams = nullptr;
    // Pictures: for the ids of the next run(), a device row of 3072 BF16 per id that replaces its embedding (null
    // entries: the token's own). Ids at or above kVocab stand for picture rows (the engine's keys, so the conversation
    // cache tells pictures apart); they are read as [IMG] wherever a token is needed (the MTP head). Set before run(),
    // cleared after it by the caller.
    const uint16_t* const* media_rows = nullptr;

private:
    Forward() = default;
    // A snapshot inside a chunk: the state after the chunk's first `rows` rows (1 .. n - 1) into the entry at dst.
    struct SnapIn {
        uint8_t* dst = nullptr;
        int rows = 0;
    };
    // snaps: ascending rows, at most kSnapsInChunk (run_snap); keep_end: the exact repeats' rows (run_snap)
    Result<void> chunk(int slot, const int32_t* ids, int n, int logit_rows, const uint16_t* const* media = nullptr,
                       std::span<const SnapIn> snaps = {}, bool keep_end = false);
    // run() and run_snap() (at empty: no snapshot)
    Result<void> run_rows(int slot, std::span<const int32_t> ids, int logit_rows, std::span<const SnapAt> at, bool prompt_form,
                          bool keep_end = false);
    // keep_end: pass() of a prompt chunk with end_slot_ >= 0 keeps that slot's rows (the GDP inputs of its last 2 rows,
    // the head's input of its last row); per slot the position after them and where the 2 rows start (-1: none)
    int end_slot_ = -1;
    uint16_t* endx_ = nullptr;   // [slots][32][kEndRows][kGdpIn] bf16
    uint16_t* endh_ = nullptr;   // [slots][3072] bf16
    std::vector<int> end_at_, end_rows_;
    uint16_t* end_x(int slot, int gdp) const noexcept {
        return endx_ + (static_cast<size_t>(slot) * kGdpLayers + static_cast<size_t>(gdp)) * kEndRows * kGdpIn;
    }
    uint8_t* snap_entry(int slot, int k) const noexcept {
        return snap_ + static_cast<size_t>(snap_mem_[static_cast<size_t>(slot * o_.snapshots + k)]) * snapshot_bytes(o_);
    }
    // the entry counts as empty (its memory stays the holder's); its memory back (shelves only: else it is the slot's)
    void snap_hide(int slot, int k) noexcept {
        snap_pos_[static_cast<size_t>(slot * o_.snapshots + k)] = -1;
        ++snap_gen_[static_cast<size_t>(slot * o_.snapshots + k)];
    }
    void snap_release(int slot, int k) noexcept;
    // the entry about to be written: empty, on memory of its own (the caller made sure there is some: snap_own)
    Result<void> snap_begin(int slot, int k) {
        return snap_own(slot, k) ? Result<void>{} : fail("slot {}: no memory for snapshot {}", slot, k);
    }
    // the holders' places in the caches (a holder's number until exchange()), their rows' first: Row::base
    int place_of(int h) const noexcept { return place_[static_cast<size_t>(h)]; }
    int row_base(int h) const noexcept { return place_of(h) * stride_; }
    size_t row_region(int layer) const noexcept { return static_cast<size_t>(layer) * static_cast<size_t>(holders()) * static_cast<size_t>(stride_); }
    // whether `slot`, at position p, can run rows up to `end`: their cache memory is there and no other holder's
    Result<void> rows_ok(int slot, int p, int end) const {
        if (end > kv_room(slot)) return fail("slot {}: rows up to {} without cache memory (it has {})", slot, end, kv_room(slot));
        return kv_own(slot, p - 1) ? Result<void>{} : fail("slot {}: rows from {} on are another conversation's too", slot, p);
    }
    // pass() of a prompt chunk: snap_n_ > 0, each GDP layer's state after the first snap_in_[x].rows rows goes to
    // snap_in_[x].dst (the layer's kStateBytes at dst + gdp index x kStateBytes, the snapshot's layout)
    std::array<SnapIn, kSnapsInChunk> snap_in_{};
    int snap_n_ = 0;
    // run_packed: the pieces of the packed chunk pass() runs (empty otherwise): rows row0 .. row0 + n - 1 of the chunk
    // are `slot`'s, its last lr rows kept for the head, its in-chunk snapshots (rows counted from row0), keep_end's
    // rows; the GDP cores run in pk_cuts_ + 1 launches (seq_ holds [launch][piece] gdp::Seq); pk_end_: the largest
    // position + 1 of a row (whether the DSA queries are needed); pk_ids_: the chunk's ids (pictures keys as [IMG])
    struct PackPart {
        int slot = 0, row0 = 0, n = 0, lr = 0;
        std::array<SnapIn, kSnapsInChunk> snaps{};
        int nsnap = 0;
        bool keep = false;
    };
    std::vector<PackPart> pk_;
    int pk_cuts_ = 0, pk_end_ = 0;
    std::vector<int32_t> pk_ids_;
    // mtp_chunk for every piece of the packed chunk: all their head rows in passes of up to rows_ rows
    Result<void> mtp_packed();
    uint64_t* mrows_ = nullptr;        // device [max_chunk]: this chunk's picture rows (media_rows), allocated on first use
    bool media_chunk_ = false;         // pass(): the chunk has picture rows
    std::vector<int32_t> clean_ids_;   // the chunk's ids with picture keys read as [IMG]
    std::vector<uint64_t> mrows_host_;
    // The GPU work of n rows: a prompt chunk of `slot` (decode false; slot < 0: run_packed's pieces in pk_, their row
    // tables written by it), or a decode step whose rows' slots and positions are in drow_ / dpos_ (no host sync unless
    // a probe is set); window > 1: nseq slots of `window` rows each, their GDP tables in wseq_ / wout_.
    Result<void> pass(int n, int logit_rows, bool decode, int slot, int window = 1, int nseq = 0);
    // moe < 0: the MTP head's (no router probe).
    Result<void> routed(int moe, const MoeW& m, int n, int p0, const uint16_t* xs, float* out);
    Result<void> routed_host(int moe, const MoeW& m, int n, int p0, float* out);   // option moe_host, after the router
    // decode's routed branch on stream s (s_, or s3_ beside the mixer: lever 57); its expert rows in da16_
    Result<void> routed_decode(int moe, const MoeW& m, int n, int p0, const uint16_t* xs, float* out, cudaStream_t s);
    // experts_cache: after the grouping, before the products; rows 0: a decode step
    Result<void> bring_experts(const MoeW& m, int rows, cudaStream_t s);
    Result<void> shared_decode(const MoeW& m, int n, cudaStream_t ss);   // decode's shared expert into fsh_ (fork_)
    // lever 57b (prompt_side): a prompt chunk's routed branch on stream s in the App's form, routed()'s kernels and
    // values; front: router, choice, latent down, grouping, A4 rows (reads xs only); else the experts, the combine and
    // latent up into out, the expert rows and latent up's int8 rows in fproj_ behind the shared expert's w1 rows
    Result<void> routed_beside(const MoeW& m, int n, const uint16_t* xs, float* out, cudaStream_t s, bool front);
    // The decode graphs were captured with this moe_grouped; a step or draft with the other drops them first.
    void graph_form();
    void drop_mgraphs();
    bool graph_grouped_ = true;
    int graph_fuse_ = 7;   // the MTP graphs were captured with this fuse
    int* rticket_ = nullptr;   // k::route_group's ticket (device, zero between launches)
    // moe_mk: its counter block (device, zero between launches) and whether the formats allow it
    unsigned* mksync_ = nullptr;
    bool mk_ok_ = false;
    Result<void> moe_mk_block(const MoeW& m, int n, const k::Write3& w, const k::ReadTo* q, int nq);
    // The MTP head over n rows whose tokens, h sources and cache rows are in mids_, mhsrc_, mrow_ (h: mh_ row
    // mhsrc_[r] >= 0, else row -1 - mhsrc_[r] of c2); logits and their argmax (amax_) when `head`. need_q: a row may
    // be at position 2,048 or later (the indexer's query). t0 (lever 95): rows 0 .. t0 - 1 end in the head's cache,
    // the outputs of rows t0 .. n - 1 are rows 0 .. n - t0 - 1 of mout_, logits_ and amax_.
    Result<void> mtp_pass(int n, bool decode, const uint16_t* c2, bool head, bool need_q = true, int t0 = 0);
    // Attention layer `layer` of kern/dsa's caches (0..7 the trunk's, 8 the MTP head's) on rows x [n][3072]: the input
    // and indexer products, LayerNorm into xn and wq_b when need_q, append + decode / prompt in pieces; out bmid_.
    // t0 > 0 (dead_end): rows 0 .. t0 - 1 only write their caches (one append, no queries), rows t0 .. n - 1
    // attend, their outputs in bmid_ rows 0 .. n - t0 - 1; t0 >= n: caches only, from the k | v rows of the input product.
    // q8: also the int8 group rows of wo's input there, in the outputs' rows (qcore8). a4: the A4 rows instead (qcore4),
    // only if every prompt launch of the call runs one CTA per row; *a4_done says whether they were written (else the
    // bf16 rows were, whatever a4->keep16 says).
    Result<void> attend(const DsaW& d, int layer, int n, bool decode, const uint16_t* x, uint16_t* xn, const dsa::Row* rows, bool need_q,
                        int t0 = 0, const k::Q8To* q8 = nullptr, const k::A4To* a4 = nullptr, bool* a4_done = nullptr);
    void mrow(int r, int slot, int pos) noexcept { mrow_[r] = dsa::Row{row_base(slot), pos}; }
    // After a prompt chunk of n rows (ids): the head over `slot`'s pending rows and the chunk's rows but the last (in
    // prompt form, pieces of at most rows_), whose next tokens are all known now; the last row stays pending.
    Result<void> mtp_chunk(int slot, int n, const int32_t* ids);
    // Appends trunk rows xa_[xrow .. xrow + n) of `slot` to its pending rows; toks[j]: the token fed at row j's position.
    // Rows that would not fit (steps without draft() between them) go through the head first.
    Result<void> mtp_pend(int slot, int xrow, int n, const int32_t* toks);
    int gstate(int slot) const noexcept { return slot * banks_ + bank_[static_cast<size_t>(slot)]; }
    // A block linear: linear() (weights.h), or inside a prompt chunk with prompt_a8 a K8 matrix on int8 rows (the
    // rows quantized into q8_ first), with prompt_t4x2 an NVFP4 matrix on A4 rows (quantized into a4q_ first).
    cudaError_t lin(const Linear& m, const uint16_t* x16, int ldx, float* y, int ldy, int n, cudaStream_t s);
    // The dense / shared expert's second half: y = w2 sqrelu(h) for h [n][cols] f32 (sqrelu's rows in bmid_).
    // in_kind >= 0: probe.input gets those rows (InKind, tensor layer in_layer) where they are BF16.
    cudaError_t act_lin(const Linear& w2, const float* h, int cols, float* y, int n, cudaStream_t s, int in_kind = -1, int in_layer = -1);
    // probe.input for MoE layer `moe` (its tensor layer from the block plan); nothing without a probe or for the MTP head
    void probe_moe_input(int kind, int moe, int n, const uint16_t* x, int ld, int K);
    void prof_flush(int n);   // NIBBLER_NANO_PROF (forward.cpp): a prompt chunk's step times to the totals and the file

    const Weights* w_ = nullptr;
    ForwardOptions o_;
    cudaStream_t s_ = nullptr;
    std::vector<int> pos_;   // per slot
    int rows_ = 0;           // rows of the row buffers: max(max_chunk, drows_)
    int banks_ = 1;          // GDP states per slot and layer: mtp + 1
    int wmax_ = 1;           // rows of a slot's window at most: max(mtp, copy) + 1; also the MTP rows pending per slot
    int drows_ = 0;          // rows of a decode step at most: step_rows, or slots x wmax_
    std::vector<int> bank_;  // per slot: the bank holding its state
    // the last windowed step, until accept(): per slot its first row (-1: none), window and bank before the step
    std::vector<int> wrow_, wwin_, wbank_;
    std::vector<int32_t> wids_;   // that step's ids
    bool wide_ = false;           // the step being captured / run has a window past the banks: GDP inputs into gsave_
    // mtp or copy, [32][drows_][kGdpIn] bf16: GDP inputs of an eager wide step's rows (by launch row), or the lazy
    // commit's staged rows (kern/gdp's layout, gdp::kStageRow of each row; slot s's at rows s x srows_ ..)
    uint16_t* gsave_ = nullptr;
    // copy: the GDP state of `slot` (at the bank of its row banks_ - 1) on through rows row0 .. row0 + n - 1 of gsave_
    Result<void> gdp_replay(int slot, int row0, int n);
    // Lazy commit (gdp_lazy): per slot the rows pending on its GDP state (staged in gsave_, replayed by its next pass)
    // and whether its last windowed step was lazy (accept() keeps by it); the staged rows a slot owns, drows_ / slots
    std::vector<int> gpend_;
    std::vector<uint8_t> wlazy_;
    int srows_ = 0;
    // The pending rows of `slot` (< 0: of every slot) replayed and stored in place: one window launch per GDP layer
    // with no rows of its own, then a sync. Before anything reads or replaces the GDP state other than a decode pass.
    Result<void> gdp_flush(int slot);
    Result<void> rows_host(int slot, int from, int n, int stride, uint8_t* host, bool save);
    // MTP per slot: the head's cache holds positions < mpos_; pend_ trunk rows (positions mpos_ ..) wait in mh_ rows
    // slot x wmax_ + j with the tokens after them in ptok_ (the last one's comes with the next pass)
    std::vector<int> mpos_, pend_;
    std::vector<int32_t> ptok_;
    int logit_rows_ = 0, lfill_ = 0;
    bool a8_ = false;          // pass() is running a prompt chunk with prompt_a8
    int8_t* q8_ = nullptr;     // prompt_a8: int8 activation rows [rows][4096] (the w2 rows of act_lin go to bmid_)
    float* xs8_ = nullptr;     // their scales: [rows] (prompt_a8 1) or [rows][12288 / 32] (2)
    bool t4_ = false;          // pass() is running a prompt chunk with prompt_t4x2 (and t4x2)
    uint8_t* a4q_ = nullptr;   // prompt_t4x2: A4 rows [rows][kern::a4_row_bytes(4096)] (a w2's rows go to bmid_)
    float* a4u_ = nullptr;     // their units [rows]
    unsigned* a4c_ = nullptr;  // qgdp4: per row the heads the GDP core has finished (kern/gdp Layer::done; 0 between launches)
    // prompt_graph_rows: one exec per shape of a chunk's graph (its node count: snapshots inside the chunk, the
    // attention's rounds and the dead end change it), updated with each chunk's capture; pcap_: capturing on s_
    static constexpr size_t kPromptGraphs = 8;
    struct PromptGraph {
        size_t nodes = 0;
        std::vector<uint32_t> clusters;   // cluster size per node: an update does not change it (forward.cpp cluster_shape)
        uint64_t used = 0;
        cudaGraphExec_t x = nullptr;
    };
    std::array<PromptGraph, kPromptGraphs> pgraphs_{};
    uint64_t pgraph_use_ = 0;
    bool pcap_ = false;
    Result<void> prompt_graph_launch();
    cudaGraphExec_t a4g_[3] = {};   // qgdp4: the last core + follower graph per set of core forms, updated with each launch's capture
    std::vector<uint32_t> a4g_clusters_[3];   // their cluster sizes: an update would keep the old ones (forward.cpp cluster_shape)
    int gdp_forms(const int32_t* seqs, int P) const;
    cudaError_t gdp_core(const gdp::Layer& L, const int32_t* seqs, int P, int forms);
    // qgdp4: one GDP core launch (L with done = a4c_, P sequences at seqs) and kern/gdp's a4_follow beside it writing
    // GDP wo's A4 rows of bmid_'s rows into a4q_ / a4u_, as one graph on s_ (`label`: its profile mark)
    Result<void> core_a4(const gdp::Layer& L, const int32_t* seqs, int P, const char* label);
    // qfuse: the bf16 rows whose A4 rows (a4q_, a4u_) / int8 rows (q8_, xs8_, prompt_a8 2) a producer wrote; lin() on
    // those rows skips its quantization. Cleared by every other write of those buffers.
    const uint16_t* a4_src_ = nullptr;
    const uint16_t* q8_src_ = nullptr;
    // router8 with prompt_a8 2 (short8): the codes [rows][3072] and group scales [rows][96] of the chunk's shortcut
    // read as the router and latent down take them; in xs_ (codes, then at row rows_ of them the scales) when the read
    // wrote them (xs8_ready_), else quantized from xs_'s bf16 rows into q8_ / xs8_ (routed(): after the shared expert)
    bool short_int8(const MoeW& m) const noexcept { return a8_ && short8 && o_.prompt_a8 == 2 && m.gate.is8() && m.down.is8(); }
    bool xs8_ready_ = false;
    float* xs_scales() const noexcept { return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(xs_) + static_cast<size_t>(rows_) * kDim); }
    // The router product or latent down on the shortcut read's rows xs; int8: q, qs its codes and scales
    cudaError_t short_lin(const Linear& m, const uint16_t* xs, const int8_t* q, const float* qs, float* y, int ldy, int n, cudaStream_t s);
    // device buffers
    uint16_t* R_ = nullptr;
    uint16_t *xa_ = nullptr, *xs_ = nullptr, *xf_ = nullptr;
    float* fproj_ = nullptr;
    uint16_t* bmid_ = nullptr;
    float *fout_ = nullptr, *fsh_ = nullptr, *froute_ = nullptr;
    float* fz_ = nullptr;
    float* wts_ = nullptr;
    float* flat_ = nullptr;
    uint16_t* lat16_ = nullptr;     // f16 latent rows: [rows] (moe_host: [rows x 10], by slot)
    float* fh_ = nullptr;           // moe_host only: f32 expert hidden [rows x 10][4096]
    uint16_t* a16_ = nullptr;       // f16 expert hidden [rows x 10][4096] by slot (prompt chunks, moe_mk)
    // decode's f16 expert hidden [drows x 10][4096] by pair: outside fproj_'s first drows rows (lever 57: the mixer's
    // input product writes those while the routed branch runs), in the work region's room behind them when there is
    // room (chunks of at least ~2.1 x drows rows), else a buffer of its own
    uint16_t* da16_ = nullptr;
    float* fparts_ = nullptr;       // moe_sparse: decode w2 chain parts [drows x 10][8][768]
    // decode passes on two streams (NIBBLER_NANO_FORK, on): the shared expert beside the routed branch and the indexer
    // products beside the attention input product, as graph branches; fork_ while pass() runs such a pass. The shared
    // branch's own rows: f16 x [drows][3072], w1 f32 [drows][4096], activation [drows][4096].
    cudaStream_t s2_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    bool fork_ = false;
    // lever 57 (routed_side): the routed branch's stream and its fork / join events (their own: the mixer's DSA fork
    // records ev_fork_ / ev_join_ while the routed branch is still open); side_ while pass() runs such a pass
    // (lever 57b: a prompt chunk's routed branch on s3_ too; ev_smix_ marks the end of its block's mixer core)
    cudaStream_t s3_ = nullptr;
    cudaEvent_t ev_sfork_ = nullptr, ev_sjoin_ = nullptr, ev_smix_ = nullptr;
    bool side_ = false;
    bool side_ok_ = false;
    uint16_t* sx16_ = nullptr;
    float* sh32_ = nullptr;
    uint16_t* sm16_ = nullptr;
    float* fy_ = nullptr;           // expert outputs [rows x 10][768]: prompt bf16 by pair, decode f32 by pair, moe_host f32 by slot
    int32_t* pids_ = nullptr;       // prompt: router ids [rows][10]
    k::MoeGroup grp_{};             // prompt chunks and decode steps: the pairs grouped by expert
    uint16_t* rn_ = nullptr;
    float* logits_ = nullptr;
    // kern/dsa caches [layers][holders()][stride_] rows: KV (BF16 K | V), indexer key codes, their scales (kv_pool: in
    // the pool's reserved addresses); stride_ is max_context but with shelves (KvPool::shared_stride)
    int stride_ = 0;
    std::vector<int> place_;
    std::unique_ptr<KvPool> pool_;
    uint8_t* kv_ = nullptr;
    uint8_t* ikc_ = nullptr;
    float* iks_ = nullptr;
    float* fidx_ = nullptr;          // [rows][kIdxLd]: indexer key product | head weights | queries (f32)
    dsa::Scratch sc_{};              // kern/dsa work memory, zeroed once
    int dsa_piece_ = 64;             // rows per kern/dsa prompt launch (the scratch holds this many)
    dsa::Scratch psc_{};             // kern/dsa prompt launches' scratch in the work region's dead tail (create())
    int dsa_ppiece_ = 0;             // its rows (0: none, every launch on sc_)
    float* gdp_state_ = nullptr;                        // [32][slots x banks][gdp::kStateFloats]
    int32_t* drids_ = nullptr;      // decode: router ids [drows][10]
    int32_t* dseq_ = nullptr;       // {0, 1, 2, ..}: decode rows' latent rows and (row, rank) -> pair map
    std::vector<std::pair<uint64_t, cudaGraphExec_t>> graphs_;   // decode step per (rows, slots, windowed, wide, screened)
    std::vector<std::pair<uint32_t, cudaGraphExec_t>> mgraphs_;   // MTP draft pass per (rows, cache-only rows, dead_end, head), last used first
    // MTP head
    uint16_t* mh_ = nullptr;                   // pending trunk h [slots x wmax_][3072]
    uint16_t* mcat_ = nullptr;                 // [rows][6144]: [RMSNorm(embedding) ; RMSNorm(h)]
    uint16_t *mx_ = nullptr, *ma_ = nullptr, *mr_ = nullptr, *mres_ = nullptr, *mf_ = nullptr, *mout_ = nullptr;   // [rows][3072]
    // mapped host
    int32_t* ids_ = nullptr;        // [max_chunk]
    int32_t* rids_ = nullptr;       // router ids [max_chunk][10]
    int32_t* pair_row_ = nullptr;   // [max_chunk * 10]
    int32_t* slot_ = nullptr;       // [max_chunk * 10]
    int32_t* seq_ = nullptr;        // gdp::Seq
    int32_t* amax_ = nullptr;       // argmax results [max_logit_rows]
    float* aprob_ = nullptr;        // mtp_prob: the draft passes' probability of each argmax [max_logit_rows]
    int32_t* dpos_ = nullptr;       // decode rows' positions [drows], read by the graph's kernels
    dsa::Row* drow_ = nullptr;      // decode rows' cache rows [drows]
    dsa::Row* prow_ = nullptr;      // prompt chunk rows' cache rows [rows]
    int32_t* dstate_ = nullptr;     // decode rows' GDP state index [slots] (window 1)
    int32_t* wseq_ = nullptr;       // window > 1: gdp::Seq per slot [slots][4]
    int32_t* wout_ = nullptr;       // window > 1: GDP state index after each row [drows]
    int32_t* wpend_ = nullptr;      // gdp::Pend per slot of a step [slots][4], then gdp_flush's Seq and Pend [slots][4] each
    int32_t *mids_ = nullptr, *mhsrc_ = nullptr;   // MTP rows [rows]: tokens, h sources
    dsa::Row* mrow_ = nullptr;                      // MTP rows' cache rows [rows]
    // mtp_hot: the head's rows of the hot ids (draft only), the ids (host; argmax index -> token)
    Linear hot_{};
    std::vector<int32_t> hot_ids_;
    // mtp_hot_extra: the ring is hot rows hot_ring0_ .. + hot_ring_n_ (16-row aligned), hot_ring_at_ the next one to
    // take an id; hot_in_ [kVocab] 1 for an id in the hot set; the 16-row groups of the ring gathered at the next
    // draft(); the ring's ids of the ranking (hot_reset); the hot rows' buffer (K8 codes + scales, or BF16) and the ids
    // on the device (the gather reads them); the copy's source, the ring's ids in pinned memory (a pageable source can
    // make the copy wait for the stream), rewritten only once ev_hot_, recorded behind the last copy, has passed
    int hot_ring0_ = 0, hot_ring_n_ = 0, hot_ring_at_ = 0;
    std::vector<uint8_t> hot_in_;
    std::vector<uint8_t> hot_dirty_;
    bool hot_dirty_any_ = false;
    std::vector<int32_t> hot_tail_;
    uint8_t* hot_w8_ = nullptr;
    float* hot_s8_ = nullptr;
    uint16_t* hot_w16_ = nullptr;
    int32_t* hot_dids_ = nullptr;
    int32_t* hot_pin_ = nullptr;
    cudaEvent_t ev_hot_ = nullptr;
    HotStats hstats_;
    void hot_put(int32_t id);        // into the ring's next row (the caller checked it is outside the set)
    Result<void> hot_flush();        // the dirty groups' rows from the head, before a draft pass
    // conversation cache: [slots][snapshots] snapshots (GDP state [32][kStateBytes], then the MTP h), their positions
    // [holders()][snapshots], which snapshot each entry is (the entry's own number without shelves, else -1: none), and
    // with shelves how many entries each snapshot is and those of no entry
    uint8_t* snap_ = nullptr;
    std::vector<int> snap_pos_;
    std::vector<uint32_t> snap_gen_;
    std::vector<int> snap_mem_, snap_uses_, snap_free_;
    // head_screen (head_screen.h): per slot its margin (< 0: full head); the step's rows screened (all of its rows have
    // a margin); device work memory: f16 rows, X per row, seeds, their gathered K8 rows and exact values, survivors'
    // lists and counts, the gathered rows of the rescoring and their values; mapped: margins and counts per row
    std::vector<float> margin_;
    bool screened_ = false;
    ScreenStats sstats_;
    GraphStats gstats_;
    uint16_t* hx16_ = nullptr;
    float *hxn_ = nullptr, *hseedz_ = nullptr, *hz_ = nullptr, *hgs_ = nullptr, *hss_ = nullptr;
    int32_t *hseeds_ = nullptr, *hlist_ = nullptr, *hcount_ = nullptr;
    uint8_t *hgw_ = nullptr, *hsw_ = nullptr;
    void* hseedc_ = nullptr;        // the seeds' first pass
    int hcap_ = 0;                  // list entries per row (4 batches, at most the vocabulary)
    float* hmargin_ = nullptr;      // mapped [drows]
    int32_t* hcnt_ = nullptr;       // mapped [drows]
    // The screened head of a decode pass's n rows (graph part: screen, seeds, survivors) and after the step's sync the
    // rescoring of the survivors (or the full head when a row has too many).
    Result<void> screen_pass(int n);
    Result<void> screen_finish(int n);
    // profile: events of the last decode pass, each closing the part it names (the first one opens the pass)
    std::vector<std::pair<const char*, cudaEvent_t>> marks_;
    std::vector<cudaEvent_t> evpool_;
    bool marking_ = false;
    void mark(const char* part);
#ifndef _WIN32
    // The mapped tables (ids_ .., hmargin_ ..), whose one pointer the CPU writes and kernels read: from cudaHostAlloc
    // (one address for both under unified addressing), not the arena, whose Linux pinning (cudaHostRegister, master
    // 0.4.7) gives kernels another address than the CPU's under WSL. Freed in ~Forward.
    std::vector<std::pair<void*, size_t>> pinned_;
    Result<void*> pinned(size_t bytes, const char* what);
#endif
};

}  // namespace fp4::nano
