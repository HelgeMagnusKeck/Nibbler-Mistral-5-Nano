// kernels.h - the engine's own small kernels: the load-time re-layout of the routed experts and the shared expert
// into the forms src/kern/moe reads, the debug tap of the ref_match graph, the accept step of a round (token match
// with the device sampler, design A14), the copy of the control block at the start of a round and a state
// fingerprint for the identity tests.
// Plain launch functions (no Result: nvcc compiles C++20 and must not see <expected>).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::engine {

// One layer of routed experts as the loader leaves them (src/load: per expert gate+up stacked [1024][2048] in
// fragment order, then down [2048][512], codes stride 1.5 MiB, scales stride 192 KiB) is rewritten into the layout of
// src/kern/moe: all 256 fused gate+up matrices first (rows interleaved in groups of 8: fused row 16 i + j = gate row
// 8 i + j, 16 i + 8 + j = up row 8 i + j; then fragment order), then all 256 down matrices. Same bytes, same place
// (one copy): `tmp` must hold the layer's codes and scales (432 MiB) and is overwritten.
cudaError_t relayout_experts(uint8_t* codes, uint8_t* scales, int experts, uint8_t* tmp, cudaStream_t s);

// The shared expert's gate_proj [512][2048] and up_proj [512][2048] BF16, stored back to back at `gate_up`, become
// the interleaved [1024][2048] matrix of moe_interleave_gate_up, in place. `tmp` holds 4 MiB.
cudaError_t interleave_shared(uint16_t* gate_up, uint8_t* tmp, cudaStream_t s);

// Debug tap (ref_match graph): waits for the previous kernel (PDL), then copies `n` floats src -> dst.
// Up to three pieces per launch.
struct TapPiece {
    const float* src = nullptr;
    float* dst = nullptr;
    int n = 0;
};
cudaError_t tap(TapPiece a, TapPiece b, TapPiece c, cudaStream_t s);

// First node of every round: copies the control block the host wrote into mapped memory (`words` 32-bit words) to
// device memory, so the kernels that read row counts and slot tables in every thread do not each cross to system
// memory (hc read from mapped memory: 14.4 ms per pass instead of 2.4). Triggers its dependents at once. One CTA per
// 4,096 words (prompt chunks carry row tables of up to 4,096 rows).
cudaError_t copy_words(const int32_t* src, int32_t* dst, int words, cudaStream_t s);

// DFlash 2 taps (design section 7, spec 08 4.2 C0): row r of `src` ([rows][2048] f32, the attention read's `mixed`)
// -> dst + (r + off) * ldd, where off = *row_off (device; nullptr: 0); rows whose target lies outside
// [0, dst_rows) are skipped. Rows r < min(ncap, *nrows). PDL (waits before reading src).
cudaError_t tap_rows(const float* src, float* dst, int ldd, const int32_t* nrows, int ncap, const int32_t* row_off,
                     int dst_rows, cudaStream_t s);
// The same rounded to f16 (RN; the NVFP4 drafter's fc rounds its f32 input so, kern::draft_commit's f16 form).
cudaError_t tap_rows(const float* src, uint16_t* dst, int ldd, const int32_t* nrows, int ncap, const int32_t* row_off,
                     int dst_rows, cudaStream_t s);

// A conversation snapshot inside a prompt chunk (README "Snapshot inside the chunk"): the TAIL a read that ended at
// p = *pos0 + *snap would leave. dst[layer][e] = the chunk's raw index key of position q = 4 floor(p / 4) + e
// (rwin + layer * rwin_stride, row q - *pos0) for pos0 <= q < p, else the slot's TAIL entry (tail + *state *
// qsa::kTailFloats) as it was before the chunk's commit. *snap <= 0: nothing. Launch it before the chunk's qsa::commit
// (which waits for it before it writes the TAIL). One CTA per layer, PDL.
cudaError_t snapshot_tail(const int32_t* snap, const int32_t* pos0, const int32_t* state, const float* tail,
                          const float* rwin, size_t rwin_stride, float* dst, cudaStream_t s);

// ------------------------------------------------------------------------------------------------ the round's accept
// Design A14 (sample and match) and A11 (k per slot): per slot of the window, every row j samples its own token t_j
// from its head results (greedy = the head's argmax; sampled = the M1 sampler of sampler.h on the head's top-20, the
// draw keyed by (seed, position of t_j)); drafts are kept while d_{j+1} == t_j; the emitted tokens are t_0..t_m, cut
// at the first stop token or when the slot's budget is used up; keep = rows 0..m = the number emitted. The kernel
// writes keep into the GDN and QSA slot tables, which their commits read later in the same graph.
// Speculative sampling (AcceptSlot::spec = kSpecRs, design A14 "rs"): row j with a draft d = d_{j+1} drawn from q_j
// (the ring's DraftQ row j, valid when its pos and draft match) keeps d with probability min(1, p_j(d) / q_j(d)) (u
// from stream 1), else draws from norm(max(0, p_j - q_j)) over p_j's kept candidates (stream 2) and stops; the last
// row draws from p_j as always (stream 0). Streams 1, 2 are keyed by counter (position of the token, stream, anchor
// position, 0). A row whose DraftQ does not match falls back to the match rule. Leaves (the tree) keep the match rule
// on row 0's token: when d_1 is refused, a leaf whose id the residual draw gave is taken (its row draws t_1 as always);
// the token itself is the rule's, so leaves change no distribution.

inline constexpr int kAcceptRows = 128;   // rows of the largest window bucket (a wide copy round, core.h kMaxWide)
inline constexpr int kAcceptCand = 20;    // candidates per row from the head (core.h kTopK)
inline constexpr int kAcceptStops = 16;   // stop ids per slot besides the two end tokens

enum : int32_t { kAcceptMatch = 0, kAcceptAll = 1, kAcceptForced = 2 };
enum : int32_t { kAcceptGoOn = 0, kAcceptStop = 1, kAcceptLength = 2 };   // AcceptOut::finish

// One slot of the window (mapped control block, written by the host before the launch).
struct AcceptSlot {
    int32_t row0, nrows;      // its rows in the window (nrows = 0: entry unused)
    int32_t pos0;             // position of row 0 (the anchor)
    int32_t state;            // the slot (history row)
    int32_t mode;             // kAcceptMatch, kAcceptAll (keep = nrows, nothing emitted), kAcceptForced (tests)
    int32_t force_keep;       // kAcceptForced: keep this many rows (0..nrows), nothing emitted
    int32_t budget;           // tokens this round may emit at most (>= 1): max_tokens and context end
    int32_t n_stop;
    int32_t stop[kAcceptStops];
    float temperature, top_p, min_p;
    int32_t top_k;
    float presence, frequency, repetition;
    int32_t last_n;
    uint32_t seed_lo, seed_hi;
    int32_t nleaf;            // the draft tree: the last nleaf of the nrows rows are leaves (other candidates for the
                              // position of row 1, children of row 0; decode only, nrows - nleaf >= 2)
    int32_t spec;             // kSpecRs: the drafts are the slot's sampled DFlash drafts (AcceptArgs::qtab), accepted by
                              // speculative sampling (sampled kAcceptMatch slots; else ignored)
};
inline constexpr int32_t kSpecRs = 1;

// What the accept writes per slot (mapped, read by the host after the done word).
struct AcceptOut {
    int32_t keep, emitted, finish;
    int32_t take;                 // 0, or 1 + the leaf kept after row 0 (then keep = emitted = 2, token[1] its choice)
    int32_t token[kAcceptRows];   // t_0..t_{emitted-1}
    int32_t choice[kAcceptRows];  // t_j of every row (also rows after the cut; tests)
};

struct AcceptArgs {
    const AcceptSlot* slots = nullptr;
    int32_t max_slots = 0;
    const int32_t* ids = nullptr;          // [rows] the window's input tokens (row 0 = anchor, then the drafts)
    const int32_t* argmax = nullptr;       // [rows] head results
    const int32_t* top_id = nullptr;       // [rows][kAcceptCand]
    const float* top_logit = nullptr;      // [rows][kAcceptCand]
    const int32_t* history = nullptr;      // [states][ld_history] the tokens of each slot by position (penalties)
    int32_t ld_history = 0;
    int32_t* gdn_keep = nullptr;           // &gdn slot table[0].keep; entry i at gdn_keep + i * gdn_stride
    int32_t gdn_stride = 0;
    int32_t* qsa_keep = nullptr;           // &qsa slot table[0].keep
    int32_t qsa_stride = 0;
    AcceptOut* out = nullptr;              // [max_slots]
    // DFlash 2 (design A11, src/kern/draft README 5); nullptr without the drafter. Per slot of the window:
    // ring_end[state] = pos0 + keep (only kept rows land in the ring) and draft_slot[i] = the next block's
    // DraftSlot {ring = state, anchor = t_{keep-1}, pos = pos0 + keep, lo = 0}, both in device memory.
    int32_t* ring_end = nullptr;           // [states]
    int32_t* draft_slot = nullptr;         // [max_slots][4]
    // The draft tree (slots with leaves): take into the GDN and QSA slot tables (gdn take = 1 + leaf, qsa take = 1 +
    // the leaf's window row), and the DFlash commit rows of the rows not kept get position INT_MAX (two rows of a
    // slot share position p + 1; only the kept one may land in the ring).
    int32_t* gdn_take = nullptr;           // &gdn slot table[0].take, stride gdn_stride
    int32_t* qsa_take = nullptr;           // &qsa slot table[0].take, stride qsa_stride
    int32_t* drow = nullptr;               // [rows][2] DraftCommitRow {ring, pos}
    const void* qtab = nullptr;            // speculative sampling: kern::DraftQ [states] (src/kern/draft), or nullptr
};
cudaError_t accept(const AcceptArgs& a, cudaStream_t s);

// The draft tree's PLE rings (src/engine/README "Draft tree"). A leaf at position P (= its slot's p + 1) runs PLE with a
// ring of its own (`spare`): ring rows are position-addressed and the slot's row 1 writes P in its own ring. Before
// layer 0 (commit = false) the rows of positions P - 3, P - 6, P - 9 (its conv taps) are copied from the slot's ring
// to the spare one; after the accept (commit = true) the leaf's own row P goes into the slot's ring when the accept
// kept it (qsa take of its owner == 1 + its window row). Rows of `width` floats, `ring_rows` per ring.
struct LeafRow {
    int32_t state, pos, row, owner, spare, pad[3];
};
cudaError_t leaf_ring(const LeafRow* leaves, const int32_t* n, int cap, float* ring, int ring_rows, int width,
                      bool commit, const int32_t* qsa_take, int qsa_stride, cudaStream_t s);

// ------------------------------------------------------------------------------------------------ score mode (A7)
// Per row i < min(ncap, *n_live) of f32 logits ([ncap][ldl], vocab entries): lse; the 256 largest logits (value desc,
// id asc, exact radix select on the f32 order) as ids and log-probabilities; the mass of all other ids (summed
// directly); log p(next[i]) (NaN for next < 0); and if *has_gather, log p of gather[i][0..255] and the mass of all
// ids outside that row. One CTA of 1,024 threads per row, ~66 KB of shared memory, five reads of the row. PDL.
inline constexpr int kScoreK = 256;
struct ScoreArgs {
    const float* logits = nullptr;
    int32_t ldl = 0, vocab = 0, ncap = 0;
    const int32_t* n_live = nullptr;
    const int32_t* next = nullptr;          // [ncap]
    const int32_t* has_gather = nullptr;    // device or mapped flag
    const int32_t* gather = nullptr;        // [ncap][256]
    int32_t* top_id = nullptr;              // [ncap][256]
    float* top_lp = nullptr;                // [ncap][256]
    float* rest = nullptr;                  // [ncap]
    float* next_lp = nullptr;               // [ncap]
    float* g_lp = nullptr;                  // [ncap][256]
    float* g_rest = nullptr;                // [ncap]
};
cudaError_t score_select(const ScoreArgs& a, cudaStream_t s);

// dense_w4 calibration (NIBBLER_W4_HESS, debug): H += X^T X over the rows r < min(ncap, *nrows) of the bf16 rows X
// ([ncap][ld], K columns, K % 128 == 0), f32 accumulation on the tensor cores (wmma bf16 16x16x16), only the 128 x 128
// tiles on and above the diagonal (H's lower tiles are left alone). *count += the rows read (u64). PDL.
cudaError_t hess_accum(const uint16_t* x, int ld, int K, const int32_t* nrows, int ncap, float* H,
                       unsigned long long* count, cudaStream_t s);

// QSA pruning study (NIBBLER_DUMP_QSA, debug): the index queries ([ncap][4][128] f32, chunk row r at position *pos0
// + r) of every row r < min(ncap, *nrows) whose position is a multiple of 64 -> dst + (position / 64) * 512, rows
// beyond dst_rows skipped. PDL.
cudaError_t dump_iq(const float* iq, const int32_t* nrows, int ncap, const int32_t* pos0, float* dst, int dst_rows,
                    cudaStream_t s);

// Tests: adds sum_i mix(salt + i, word_i) over `words` 32-bit words at p to *acc (u64; order-free integer sum, so
// the result is deterministic). A fingerprint of state buffers for the bit-identity tests.
cudaError_t hash_add(const void* p, size_t words, uint64_t salt, unsigned long long* acc, cudaStream_t s);
// Tests: the drafter ring of one slot, cells whose tag t lies in [lo, hi): sum of mix(t, layer, word) over the
// cell's keys and values of the 5 layers, plus the tags (ring layout of src/kern/draft: kv[ring][5][2064][1024 B]).
cudaError_t hash_ring(const uint16_t* kv, const int32_t* tag, int ring, int lo, int hi, unsigned long long* acc,
                      cudaStream_t s);

}  // namespace fp4::engine
