// forward.h - Mistral 5 Nano on the GPU for `slots` sequences, each with its own GDP states and KV region: a slot's
// prompt rows in chunks through all 40 blocks (every linear a kern/prod product over all rows of the chunk, the GDP
// core from kern/gdp, attention from kern/dsa), and decode steps of one token for each of up to `slots`
// slots, one row each. Prompt chunks group the routed experts' rows on the device and run every expert's w1 and w2 as
// tensor-core tiles in one launch (moe_prompt.h; option moe_host: the old host-sorted path, a sync and two launches
// per expert); a decode step keeps everything on the device (moe_decode.h: the rows' (row, rank) pairs grouped by
// expert, so rows that share an expert read it once; gdp::decode; each row's slot and position read on the device)
// and is one CUDA graph per row count. Every row has the bits it has alone: a prompt row, a
// decode row alone and a decode row beside others agree. Attention is kern/dsa's (the lightning indexer's top-2,048
// past 2,048 tokens, all earlier tokens before), its caches per layer and slot: BF16 K|V 1,024 B + indexer key 132 B
// per token.
//
// Option mtp (docs/nano/07): the MTP draft head with its own KV cache per slot. draft() proposes up to `mtp` tokens per
// slot; step() with a window of W rows per slot verifies them (rows of one slot at consecutive positions, causal
// within the window; the GDP layers store the state after every row, kern/gdp window); accept() keeps the first rows
// and rolls the rest back (positions, and the GDP state through a bank index: W banks per slot and layer, no copy).
// The head's cache entry for position p is computed from (token p + 1, the trunk's h at p) as soon as token p + 1 is
// known: the trunk rows a pass or an accept() leaves are pending in mh_ until the next draft() or prompt chunk.
// Option mtp_hot (with mtp): the drafts' logits only over a hot subset of the vocabulary (hot_vocab.inc, ids ranked by
// count in the model's own answers, then by count in this repo's public text, then ascending ids), argmax over the
// subset. The head's rows of those ids are gathered once into a matrix of their own: a derived, draft-only second copy
// of mtp_hot head rows (32,768: 1/8 of the head, 0.19 GiB BF16), kept because drafting reads it instead of the whole
// head (1.5 GiB) per draft step. Verification stays on the full head, so the tokens are the same; only drafts outside
// the subset are lost.
//
// Option copy (copy drafts, engine.cpp): a slot's window may be longer than mtp + 1 rows, up to copy + 1 (drafts the
// engine copies from the prompt or the text so far). The GDP state banks stay mtp + 1 per slot: rows past them store
// no state; their GDP inputs (the fused input product's rows, bf16) are kept per layer, and accept() of more rows than
// the banks hold replays the kept rows past the last bank on its state (gdp::prompt, the window's bits).
//
// Conversation cache (engine.cpp): a slot's KV and indexer entries stay valid for every prefix of what it was fed, so a
// slot can go on from its own position, or from any earlier one once its recurrent state is back: snapshot() keeps
// the GDP state of all 32 layers (S and conv history, 28.4 MB) and, with mtp, the trunk's h of the last position
// (6 KiB; the head's cache below it is complete then); restore() puts them back and sets the position. Entries past
// the position are stale but never read: a row attends only to positions up to its own, written before it.
#pragma once

#include <cuda_runtime.h>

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
#include "src/nano/moe_prompt.h"
#include "src/nano/weights.h"

namespace fp4::nano {

struct ForwardOptions {
    int max_chunk = 512;        // prompt rows per pass through the blocks
    int max_logit_rows = 1;     // logits are kept for the last this-many rows of a run() call (at least `slots`)
    int max_context = kTopK;    // tokens per sequence, 1 .. 2^21 (the caches are sized for it)
    int slots = 1;              // sequences (1..32): decode steps of up to this many rows
    int mtp = 0;                // MTP draft depth (0..3; the weights must have the head): windows of up to mtp + 1 rows
    int mtp_hot = 0;            // with mtp: drafts over this many hot ids (rounded up to 16; 0 = the whole head)
    int snapshots = 0;          // state snapshots per slot (0..8), 28.4 MB each (conversation cache)
    // Copy drafts: windows of up to copy + 1 rows per slot (0..63; 0: up to mtp + 1). Rows past mtp + 1 keep their GDP
    // inputs for accept()'s replay: [32][slots x (copy + 1)][18528] bf16 (1.19 MB per row of a step).
    int copy = 0;
    // Prompt chunks' routed experts the old way, for comparison: router choice to the host (a sync per MoE layer),
    // pairs sorted there, two products per expert, the f32 hidden [rows x 10][4096] (+671 MB at chunk 4,096).
    bool moe_host = false;
    // Prompt chunks (not decode steps, not the MTP head) run the trunk's K8 linears (trunk8; all but latent down) on
    // int8 activation rows, kern/prod's W8A8 tiles (int8 x int8 mma): 1 = one scale per row (prod8a8), 2 = a
    // power-of-two scale per 32 values (prod8g); 0 off (README "Int8 prompt rows"). The rows are quantized by
    // kern/prod's one-pass kernel, in front of dense / shared w2 inside the squared ReLU (a8.h). Prompt rows then no
    // longer have decode's bits (every row still has the bits it has alone, whatever the chunk). Work memory:
    // [max_chunk][4096] codes and their scales.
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
    // K|V of every attention layer (the MTP head's too) in the model's trained FP8 form (params.json dsa.fp8_kv_cache,
    // kern/dsa KvFmt::fp8): 528 instead of 1,024 bytes per layer and token, so more context fits. Option, default off.
    bool kv8 = false;
    // Routed experts' w2 over the hidden units in use only (moe_sparse.h; the weights loaded with PlanOptions::
    // moe_sparse): about 88 % of h is exactly zero after the squared ReLU, so a pair reads about 12 % of w2's codes.
    // Prompt chunks and decode steps alike (w1 stays tensor-core tiles; with prompt_moe4 the prompt's w1 runs on A4
    // rows of x and writes h as A4 rows, and w2 runs on them over the unit-major codes: the bits of prompt_moe4's
    // fused kernel; Forward::w2a4 false: f16 h and f16 w2 tiles).
    // Not the bits of the fragment-order products: a fixed sum of its own (every row still has the bits it has alone,
    // prompt and decode agree on w2). Option, default off.
    bool moe_sparse = false;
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

class Forward {
public:
    // Device bytes create() takes from the arena for these options.
    static size_t device_bytes(const ForwardOptions& o);
    // Attention cache bytes per token of one slot (KV + indexer keys of every attention layer, the MTP head's too).
    static size_t cache_bytes_per_token(const ForwardOptions& o);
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
    Result<void> draft(std::span<const int> slots, std::span<const int32_t> next, int depth, std::span<int32_t> out);
    int mtp() const noexcept { return o_.mtp; }
    // Conversation cache. snapshot: `slot`'s state at pos(slot) into its snapshot k (not inside a windowed step; with
    // mtp the head's pending rows but the last go through the head first). restore: `slot` goes on from snapshot k's
    // position (the caller guarantees the slot was fed the same tokens up to there). snap_pos: -1 when empty.
    Result<void> snapshot(int slot, int k);
    Result<void> restore(int slot, int k);
    int snapshots() const noexcept { return o_.snapshots; }
    int snap_pos(int slot, int k) const noexcept { return snap_pos_[static_cast<size_t>(slot * o_.snapshots + k)]; }
    void drop_snap(int slot, int k) noexcept { snap_pos_[static_cast<size_t>(slot * o_.snapshots + k)] = -1; }
    // Bytes of one snapshot (GDP state of every layer, plus the MTP head's h with mtp).
    static size_t snapshot_bytes(const ForwardOptions& o);
    int mtp_hot() const noexcept { return static_cast<int>(hot_ids_.size()); }   // hot ids of the drafts (0: whole head)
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
    // f32 [rows][262144], device; rows = the logit_rows of the last run().
    const float* logits() const noexcept { return logits_; }
    int logit_rows() const noexcept { return logit_rows_; }
    // argmax of each kept logits row (device kernel, host result).
    Result<void> argmax(std::span<int32_t> out);
    int pos(int slot) const noexcept { return pos_[static_cast<size_t>(slot)]; }
    int pos() const noexcept { return pos(0); }
    cudaStream_t stream() const noexcept { return s_; }
    // The streams R [rows][3][3072] BF16 of the last run()'s last chunk (device), for tests.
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
    // with prompt_moe4 and moe_sparse: w1 writes h as A4 rows and w2 runs on them (experts_w2_units_a4); false: h f16,
    // w2 on f16 tiles (experts_w2_units16), the form before (also NIBBLER_NANO_W2A4=0 at create, for A B runs)
    bool w2a4 = true;
    // with w2a4: w1 on 256 x 64 tiles (moe_prompt.h experts_w1_grouped_a4q wide, the same bits); false: on Qwen's
    // 128 x 32 tiles (also NIBBLER_NANO_W1WIDE=0 at create, for A B runs)
    bool w1wide = true;
    bool t4x2 = true;   // with prompt_t4x2: false runs the K3 x f16 rows instead (tests time both forms in one process)
    // lever 29: inside a prompt chunk the stream reads write the A4 rows of the NVFP4 products they feed (GDP and DSA
    // input, dense and shared w1) and the latent combine the int8 rows of latent up, so lin() quantizes nothing for
    // them (the same codes and scales); false: lin()'s quantization passes (also NIBBLER_NANO_QFUSE=0 at create)
    bool qfuse = true;
    // Decode steps of 1..8 rows run each MoE FFN block (shared expert, routed branch, the stream write and the reads after
    // it) as one persistent kernel (moe_mk.h, lever 7 stage A) instead of its 15 graph kernels; the same bits. Not with a
    // probe, the profile or ablate bits, not for more rows, nor for formats the kernel does not cover (mk_ok()). Also
    // NIBBLER_NANO_MK=1/0 at create. A change takes effect at the next step (its own graphs).
    bool mk = false;
    bool mk_ok() const noexcept { return mk_ok_; }   // the loaded formats allow the persistent block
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
    // product, 17 the experts' w1, 18 the sparse w2. A graph per value.
    int ablate = 0;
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
    Result<void> chunk(int slot, const int32_t* ids, int n, int logit_rows, const uint16_t* const* media = nullptr);
    uint64_t* mrows_ = nullptr;        // device [max_chunk]: this chunk's picture rows (media_rows), allocated on first use
    bool media_chunk_ = false;         // pass(): the chunk has picture rows
    std::vector<int32_t> clean_ids_;   // the chunk's ids with picture keys read as [IMG]
    std::vector<uint64_t> mrows_host_;
    // The GPU work of n rows: a prompt chunk of `slot` (decode false), or a decode step whose rows' slots and positions
    // are in drow_ / dpos_ (no host sync unless a probe is set); window > 1: nseq slots of `window` rows each,
    // their GDP tables in wseq_ / wout_.
    Result<void> pass(int n, int logit_rows, bool decode, int slot, int window = 1, int nseq = 0);
    // moe < 0: the MTP head's (no router probe).
    Result<void> routed(int moe, const MoeW& m, int n, int p0, const uint16_t* xs, float* out);
    Result<void> routed_host(int moe, const MoeW& m, int n, int p0, float* out);   // option moe_host, after the router
    Result<void> routed_decode(int moe, const MoeW& m, int n, int p0, const uint16_t* xs, float* out);
    Result<void> shared_decode(const MoeW& m, int n, cudaStream_t ss);   // decode's shared expert into fsh_ (fork_)
    // The decode graphs were captured with this moe_grouped; a step or draft with the other drops them first.
    void graph_form();
    bool graph_grouped_ = true;
    // moe_mk: its counter block (device, zero between launches) and whether the formats allow it
    unsigned* mksync_ = nullptr;
    bool mk_ok_ = false;
    Result<void> moe_mk_block(const MoeW& m, int n, const k::Write3& w, const k::ReadTo* q, int nq);
    // The MTP head over n rows whose tokens, h sources and cache rows are in mids_, mhsrc_, mrow_ (h: mh_ row
    // mhsrc_[r] >= 0, else row -1 - mhsrc_[r] of c2); logits and their argmax (amax_) when `head`. need_q: a row may
    // be at position 2,048 or later (the indexer's query).
    Result<void> mtp_pass(int n, bool decode, const uint16_t* c2, bool head, bool need_q = true);
    // Attention layer `layer` of kern/dsa's caches (0..7 the trunk's, 8 the MTP head's) on rows x [n][3072]: the input
    // and indexer products, LayerNorm into xn and wq_b when need_q, append + decode / prompt in pieces; out bmid_.
    Result<void> attend(const DsaW& d, int layer, int n, bool decode, const uint16_t* x, uint16_t* xn, const dsa::Row* rows, bool need_q);
    void mrow(int r, int slot, int pos) noexcept { mrow_[r] = dsa::Row{slot * o_.max_context, pos}; }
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
    int drows_ = 0;          // rows of a decode step at most: slots x wmax_
    std::vector<int> bank_;  // per slot: the bank holding its state
    // the last windowed step, until accept(): per slot its first row (-1: none), window and bank before the step
    std::vector<int> wrow_, wwin_, wbank_;
    std::vector<int32_t> wids_;   // that step's ids
    bool wide_ = false;           // the step being captured / run has a window past the banks: GDP inputs into gsave_
    uint16_t* gsave_ = nullptr;   // copy: GDP inputs of a wide step's rows, [32][drows_][kGdpIn] bf16
    // copy: the GDP state of `slot` (at the bank of its row banks_ - 1) on through rows row0 .. row0 + n - 1 of gsave_
    Result<void> gdp_replay(int slot, int row0, int n);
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
    // qfuse: the bf16 rows whose A4 rows (a4q_, a4u_) / int8 rows (q8_, xs8_, prompt_a8 2) a producer wrote; lin() on
    // those rows skips its quantization. Cleared by every other write of those buffers.
    const uint16_t* a4_src_ = nullptr;
    const uint16_t* q8_src_ = nullptr;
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
    uint16_t* a16_ = nullptr;       // f16 expert hidden [rows x 10][4096] by slot (decode per pair: by pair)
    float* fparts_ = nullptr;       // moe_sparse: decode w2 chain parts [drows x 10][8][768]
    // decode passes on two streams (NIBBLER_NANO_FORK, on): the shared expert beside the routed branch and the indexer
    // products beside the attention input product, as graph branches; fork_ while pass() runs such a pass. The shared
    // branch's own rows: f16 x [drows][3072], w1 f32 [drows][4096], activation [drows][4096].
    cudaStream_t s2_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
    bool fork_ = false;
    uint16_t* sx16_ = nullptr;
    float* sh32_ = nullptr;
    uint16_t* sm16_ = nullptr;
    float* fy_ = nullptr;           // expert outputs [rows x 10][768]: prompt bf16 by pair, decode f32 by pair, moe_host f32 by slot
    int32_t* pids_ = nullptr;       // prompt: router ids [rows][10]
    k::MoeGroup grp_{};             // prompt chunks and decode steps: the pairs grouped by expert
    uint16_t* rn_ = nullptr;
    float* logits_ = nullptr;
    // kern/dsa caches [layers][slots][max_context] rows: KV (BF16 K | V), indexer key codes, their scales
    uint8_t* kv_ = nullptr;
    uint8_t* ikc_ = nullptr;
    float* iks_ = nullptr;
    float* fidx_ = nullptr;          // [rows][kIdxLd]: indexer key product | head weights | queries (f32)
    dsa::Scratch sc_{};              // kern/dsa work memory, zeroed once
    int dsa_piece_ = 64;             // rows per kern/dsa prompt launch (the scratch holds this many)
    float* gdp_state_ = nullptr;                        // [32][slots x banks][gdp::kStateFloats]
    int32_t* drids_ = nullptr;      // decode: router ids [drows][10]
    int32_t* dseq_ = nullptr;       // {0, 1, 2, ..}: decode rows' latent rows and (row, rank) -> pair map
    std::vector<std::pair<uint64_t, cudaGraphExec_t>> graphs_;   // decode step per (rows, slots, windowed, wide, screened)
    std::vector<cudaGraphExec_t> mgraphs_;   // MTP draft pass per row count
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
    int32_t* dpos_ = nullptr;       // decode rows' positions [drows], read by the graph's kernels
    dsa::Row* drow_ = nullptr;      // decode rows' cache rows [drows]
    dsa::Row* prow_ = nullptr;      // prompt chunk rows' cache rows [rows]
    int32_t* dstate_ = nullptr;     // decode rows' GDP state index [slots] (window 1)
    int32_t* wseq_ = nullptr;       // window > 1: gdp::Seq per slot [slots][4]
    int32_t* wout_ = nullptr;       // window > 1: GDP state index after each row [drows]
    int32_t *mids_ = nullptr, *mhsrc_ = nullptr;   // MTP rows [rows]: tokens, h sources
    dsa::Row* mrow_ = nullptr;                      // MTP rows' cache rows [rows]
    // mtp_hot: the head's rows of the hot ids (draft only), the ids (host; argmax index -> token)
    Linear hot_{};
    std::vector<int32_t> hot_ids_;
    // conversation cache: [slots][snapshots] snapshots (GDP state [32][kStateBytes], then the MTP h), their positions
    uint8_t* snap_ = nullptr;
    std::vector<int> snap_pos_;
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
