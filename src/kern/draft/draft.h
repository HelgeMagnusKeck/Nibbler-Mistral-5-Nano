// draft.h - the DFlash 2 drafter on the GPU (spec 08 section 4, design section 7, stage 1: BF16 weights as shipped):
// the commit of kept rows into a slot's ring of keys and values, the block of 8 rows through 5 layers, the
// candidates from the target's head and the selector's greedy walk. PDL kernels, graph-capturable, no allocation;
// a slot's results have the same bits whatever other slots share the pass. See README.md.
#pragma once

#include "src/kern/head/head.h"
#include "src/kern/head/head2.h"
#include "src/kern/prod/prod.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::kern {

inline constexpr int kDraftHidden = 2048, kDraftLayers = 5, kDraftBlock = 8, kDraftDrafts = 7;
inline constexpr int kDraftHeads = 16, kDraftKvHeads = 2, kDraftHeadDim = 128, kDraftFF = 6144;
inline constexpr int kDraftTapWidth = 5 * 2048;          // a row's taps: [5][2048] f32, tap k at k * 2048
inline constexpr int kDraftRank = 256, kDraftCand = 16;
inline constexpr int kDraftWindow = 2048;                // a row at P reads keys at P - 2047 .. P
inline constexpr int kDraftRingCells = 2064;             // >= 2047 + 16 (spec 08 6.4, design A11)
inline constexpr int kDraftMask = 248077;                // embedding row of the 7 mask rows
inline constexpr int kDraftMaxSlots = 16;                // slots per pass (8 rows each; above 4 slots the products
                                                         // run as prod_rows tiles, one weight read for all rows)
inline constexpr int kDraftScratchSlots = 4;             // default scratch capacity (draft_scratch_bytes)
inline constexpr int kDraftMaxCommit = 32;               // rows per commit call
inline constexpr int kDraftTapLayers[5] = {20, 24, 28, 32, 36};   // target layers whose attention read is a tap

// One drafter layer as stored in the drafter's model.safetensors (BF16, row-major [out][in]).
struct DraftLayerWeights {
    const uint16_t* input_norm;       // input_layernorm.weight [2048]
    const uint16_t* attn_conv_base;   // attention_conv.base_kernel [2 sides][2 taps][2048]
    const uint16_t* attn_conv_proj;   // attention_conv.kernel_projection.weight [512][2048]
    const uint16_t* q_proj;           // self_attn.q_proj.weight [2048][2048]
    const uint16_t* k_proj;           // self_attn.k_proj.weight [256][2048]
    const uint16_t* v_proj;           // self_attn.v_proj.weight [256][2048]
    const uint16_t* q_norm;           // self_attn.q_norm.weight [128]
    const uint16_t* k_norm;           // self_attn.k_norm.weight [128]
    const uint16_t* o_proj;           // self_attn.o_proj.weight [2048][2048]
    const uint16_t* post_norm;        // post_attention_layernorm.weight [2048]
    const uint16_t* mlp_conv_base;    // mlp_conv.base_kernel [2][2][2048]
    const uint16_t* mlp_conv_proj;    // mlp_conv.kernel_projection.weight [512][2048]
    const uint16_t* gate_proj;        // mlp.gate_proj.weight [6144][2048]
    const uint16_t* up_proj;          // mlp.up_proj.weight [6144][2048]
    const uint16_t* down_proj;        // mlp.down_proj.weight [2048][6144]
};

// Every pointer must be readable by the device: the codebooks and the embedding may be mapped host memory
// (design A9), everything else is device memory.
struct DraftWeights {
    const uint16_t* fc;               // fc.weight [2048][10240]
    const uint16_t* hidden_norm;      // hidden_norm.weight [2048]
    DraftLayerWeights layer[kDraftLayers];
    const uint16_t* norm;             // norm.weight [2048]
    const uint16_t* hidden_proj;      // candidate_selector.hidden_projection.weight [256][2048]
    const uint16_t* pred_codebook;    // candidate_selector.predecessor_codebook [248320][256]
    const uint16_t* succ_codebook;    // candidate_selector.successor_codebook [248320][256]
    const uint16_t* embed;            // target model.language_model.embed_tokens.weight [248320][2048]
    const uint16_t* lm_head;          // target lm_head.weight [248320][2048]
};

// The weights with the fixed K-plan of every matrix (design A1). Build once at load with draft_model().
struct DraftModel {
    DraftWeights w{};
    // qkv, gu: after draft_compress the fused NVFP4 matrices q | k | v and gate | up (q, k, v, kv, gate, up are views
    // of their rows); M = 0 before.
    struct Layer { ProdMatrix kpa, q, k, v, o, kpm, gate, up, down, qkv, gu, kv; } layer[kDraftLayers];
    ProdMatrix fc, hidden_proj;
    float theta[64];                  // RoPE: f32(1e7^(-d/64)), rounded once from double
    ProdMatrix screen{};              // NVFP4 copy of lm_head for the candidate screen (draft_screen_build); M = 0: none,
                                      // the candidates come from the full BF16 head pass
    const int* hot = nullptr;         // hot vocabulary (draft_screen_build with hot > 0): screen row r holds id hot[r]
                                      // (device, ascending, screen.M ids); nullptr: row r = id r, all 248,320
    const int* extra = nullptr;       // hot screen only, optional (README "Prompt ids outside the hot set"): device
    const int* extra_n = nullptr;     // [ring][kDraftExtra] ids not in the hot set (from the ring's prompt) and
                                      // [ring] their count; each row also scores these exactly and selects among both
    bool nvfp4 = false;              // draft_compress: the drafter's matrices are NVFP4, their inputs f16
    bool tc_attn = false;             // attention on tensor cores (f16 Q, K, V, P; set by draft_compress)
    Head2 head2{};                    // stage-2 head (head2.h): set once the target's lm_head was converted to two
                                      // planes (w.lm_head is then no longer BF16): the screen's ids are rescored
                                      // with head2_rescore_ids, the unscreened path runs head2
    int scratch_slots = kDraftScratchSlots;   // slots the scratch was sized for (draft_scratch_bytes(slots)); a pass
                                              // takes at most this many
};
DraftModel draft_model(const DraftWeights& w);

// The candidate screen (README "Candidate screen"): an NVFP4 copy of the target's lm_head (E2M1 codes, an E4M3 scale
// per 16 values, one f32 scale for the matrix) in the fragment order of src/kern/prod. A round scores all 248,320 ids
// with it (0.27 GiB read instead of 0.95 GiB), takes the kDraftScreenK best per row and scores those again exactly
// from the BF16 head; the 16 best of these are the candidates. Drafts never change the output (design A14), so this
// is judged by acceptance only. Memory: draft_screen_bytes() = 286,064,640 B (0.266 GiB) of device memory, built once
// at load from m.w.lm_head; without it (m.screen.M == 0) draft_round reads the full BF16 head as before.
inline constexpr int kDraftScreenK = 32;
size_t draft_screen_bytes(int hot = 0);

// Hot vocabulary (README "Hot vocabulary", env NIBBLER_DRAFT_VOCAB in the engine): the screen holds only the rows of
// draft_hot_rows(hot) ids: the 33 added tokens 248044..248076 (chat template, thinking, tool calls), the ids most
// frequent in local code and text (hot_vocab.inc, tools/hot_vocab.py), then the lowest ids (the tokenizer's merge
// ranks). Drafts then never propose another id; the target verifies every row as before, so the output does not
// change (greedy: the same tokens; sampled: q = 0 outside the candidates, as for any id the drafter did not offer).
// Returns the row count (hot rounded up to 128) or 0 (hot <= 0 or not below the vocabulary: the full screen).
inline constexpr int kDraftAdded0 = 248044, kDraftAdded = 33;
int draft_hot_rows(int hot);
// Per ring at most kDraftExtra extra ids (DraftModel::extra): the prompt's ids outside the hot set, scored exactly
// (BF16 head or head2_rescore_ids) and offered to the selection with the screen's values, so a copied rare id can be
// drafted. Empty lists cost two small launches.
inline constexpr int kDraftExtra = 512;
// The hot screen's selection on its own (tests): rows r < *nrows (device) of z [rows][T] -> sid[r][0..31] = hot[i] (i
// itself if hot is null) of the kDraftScreenK largest z[r][i] by (value desc, i asc; -0 below +0), best first.
// 256 <= T, T % 8 == 0, T <= 262,144.
cudaError_t draft_hot_select(const float* z, int T, int rows, const int* nrows, const int* hot, int* sid,
                             cudaStream_t stream, bool pdl = true);

// The drafter's own matrices (fc and the 9 products of each layer; not hidden_projection) converted IN PLACE to
// NVFP4 (as the screen) in the memory of their BF16 weights, which are gone afterwards (no extra memory: codes and
// scales take 0.28 of the BF16 bytes). `scratch`: a draft_scratch_bytes() scratch (used as the staging area).
// Synchronises `stream`. Call once at load after draft_model, before any capture; m.w's pointers of these matrices
// then hold codes, not BF16 (only m's ProdMatrix entries may be used).
cudaError_t draft_compress(DraftModel& m, void* scratch, cudaStream_t stream);
// One BF16 matrix [M][K] (row-major at w) converted IN PLACE to NVFP4 with the same quantiser (the engine's stage-2
// modifier dense_w4): scale2 = amax / (6 448) for the matrix, per 16 values the E4M3 scale e4m3(amax_16 / 6 / scale2)
// (search: or the neighbour with the smaller squared error, as draft_compress), codes e2m1(w / (s scale2)) to the
// nearest. Codes (M K / 2 bytes, prod fragment order) then scales (M K / 16) at w; *out = the K3 matrix with
// prod_chains. scratch: device, >= M K 9 / 16 + 4 bytes, not overlapping w. Synchronises the stream (the scale goes
// through the host). M % 16 == 0, K % 256 == 0.
cudaError_t nvfp4_compress(const uint16_t* w, int M, int K, void* scratch, cudaStream_t stream, ProdMatrix* out,
                           bool search = false);
// Fills `buffer` (device, 256-byte aligned, draft_screen_bytes()) from m.w.lm_head and sets m.screen. Synchronises
// `stream` once (the matrix scale goes through the host). Call at load, after draft_model, outside any capture.
// hot > 0: the hot-vocabulary screen (draft_hot_rows(hot) rows of the same codes and scales as the full screen; the
// buffer of draft_screen_bytes(hot) also holds the id table, m.hot points into it). order (host, n ids, most wanted
// first; nullptr: hot_vocab.inc): the hot ids are the added tokens and the first ids of order, then of the merge ranks,
// up to the row count.
cudaError_t draft_screen_build(DraftModel& m, void* buffer, cudaStream_t stream, int hot = 0, const int* order = nullptr,
                               int n = 0);

// Rings of keys and values, one per conversation slot (design A9 "Drafter rings"): cell of position t = t mod 2064,
// kv[ring][layer][cell][K or V][kv head][128] BF16 (5,120 bytes per position over the 5 layers) and tag[ring][cell]
// = the position whose cells it holds, -1 = none. A block reads a cell only if its tag is the position it wants.
struct DraftRings {
    uint16_t* kv = nullptr;
    int* tag = nullptr;
    int count = 0;
};
inline constexpr size_t kDraftRingKvBytes = size_t(kDraftLayers) * kDraftRingCells * 2 * kDraftKvHeads * kDraftHeadDim * 2;
inline constexpr size_t kDraftRingTagBytes = size_t(kDraftRingCells) * 4;
// Sets the tags of ring `ring` (all rings if ring < 0) to -1: a slot given to a new conversation, or rings fresh
// from cudaMalloc. Cells themselves need no clearing.
cudaError_t draft_rings_clear(const DraftRings& rings, int ring, cudaStream_t stream);

// One slot of a block pass (device or mapped memory, read after the PDL wait): the ring of its conversation,
// the anchor token (the last committed token's successor: the bonus or the first sampled token), the anchor's
// position p (= number of committed tokens) and lo, the lowest position whose cells may be read (0 for a
// conversation committed from its start; the resume point otherwise, spec 08 5.4).
struct DraftSlot {
    int ring, anchor, pos, lo;
};

// One row to commit: the ring and the position whose taps the row holds.
struct DraftCommitRow {
    int ring, pos;
};

// Device scratch for one pass of up to `slots` (1..kDraftMaxSlots) slots and one commit of up to kDraftMaxCommit rows
// (256-byte aligned base); overwritten by every call. About 47 MB for 4 slots (27.8 MB of it the candidate logits).
// A model whose scratch holds another number of slots sets DraftModel::scratch_slots to it (draft_compress may use
// any of these scratches as its staging area).
size_t draft_scratch_bytes(int slots = kDraftScratchSlots);

// Commit (spec 08 4.2): for rows i < n (n = ncap, or min(ncap, *n_live)), taps row i at taps + i * ldt (f32,
// [5][2048], ldt % 8 == 0, 16-byte aligned) -> fc, hidden_norm, k/v projections of the 5 layers, k_norm, RoPE at
// rows[i].pos -> the ring cells of that position, then its tag. A row is written only if
// rows[i].pos < ring_end[rows[i].ring] (ring_end = nullptr: every row): the engine passes its per-slot position after
// acceptance (p + k), so only kept rows land in the ring (design A11). Positions of one call must be distinct per
// ring. 1 <= ncap <= kDraftMaxCommit. Five kernels kinds, 13 launches.
cudaError_t draft_commit(const DraftModel& m, const DraftRings& rings, const float* taps, int ldt,
                         const DraftCommitRow* rows, int ncap, const int* n_live, const int* ring_end, void* scratch,
                         cudaStream_t stream, bool pdl = true);
// The same with f16 taps (each value the f32 tap rounded to nearest, ldt % 8 == 0), NVFP4 drafter only (after
// draft_compress): the same bits as f32 taps, its fc product reads the rows once per CTA (draft_prod_rows). The scratch
// must be the one draft_compress was given (or one a draft_block has run on): it holds draft_prod_rows' counters.
cudaError_t draft_commit(const DraftModel& m, const DraftRings& rings, const uint16_t* taps16, int ldt,
                         const DraftCommitRow* rows, int ncap, const int* n_live, const int* ring_end, void* scratch,
                         cudaStream_t stream, bool pdl = true);

// Results of a round, per pass slot s < n_slots: drafts[s][0..6] (token ids d1..d7), q[s][0..6] (the chosen
// candidate's share of its path row's softmax, f32; the calibration input of design A13).
// Optional (alt != nullptr): the first position's alternatives, alt[s][0..kDraftAlt-1] with their shares alt_q:
// [0], [1] = the selector's second and third candidate for d1 (score desc, first of equal ones, the anchor as
// predecessor), [2..7] = the greedy walk that starts from the second one (its d2'..d7'). Shares as q.
inline constexpr int kDraftAlt = 8;

// Speculative sampling (design A14 "rs", README "Sampled drafts"). Per pass slot (device memory, read after the PDL
// wait): on != 0 makes the walk draw each draft from its row's distribution q instead of taking the first maximum.
// q_e = the request's sampler (temperature, top-k, top-p, min-p; no penalties) on the row's 16 selector scores
// (src = 0: the lattice row of the drawn predecessor, so q_e depends on d_{e-1}; src = 1: the head values of the row
// alone) at temperature `temperature * qtemp`. The draw of d_{e+1} at position P = pos + 1 + e uses Philox keyed by
// the seed with counter (P, kDraftStream, pos, 0). The drafts' q[] output is then the row's largest share (the
// calibration input; it does not depend on the row's own draw); alt[0..1] = the two best candidates of row 0 other
// than d_1 (by score) with their q (0 when cut), alt[2..7] = -1.
inline constexpr uint32_t kDraftStream = 3;   // Philox stream of the drafter's draw (0: target, 1: test, 2: residual)
struct DraftSample {
    int32_t on;
    uint32_t seed_lo, seed_hi;
    float temperature, top_p, min_p;
    int32_t top_k;
    int32_t src;
    float qtemp;
    int32_t pad[3];
};
static_assert(sizeof(DraftSample) == 48);
// What the accept of the next round needs (one per ring = conversation slot, device memory): the anchor position the
// drafts were drawn for, the drafts, and per row e the 16 candidate ids with their probability under q_e (0 for those
// the sampler cut). Written only for slots whose DraftSample is on (on = 1).
struct DraftQ {
    int32_t pos;
    int32_t on;
    int32_t draft[kDraftDrafts];
    int32_t pad[7];
    int32_t id[kDraftDrafts][kDraftCand];
    float q[kDraftDrafts][kDraftCand];
    float v[kDraftDrafts][kDraftCand];     // the row's 16 scores before the sampler (measurement: q calibration)
};
static_assert(sizeof(DraftQ) % 16 == 0);

struct DraftOut {
    int* drafts = nullptr;
    float* q = nullptr;
    int* alt = nullptr;
    float* alt_q = nullptr;
    const DraftSample* sample = nullptr;   // [pass slot], or nullptr: every slot takes the greedy walk
    DraftQ* qtab = nullptr;                // [ring]; required with sample
};

// One drafter pass (block 4.3, candidates 4.4, selector and greedy walk 4.5-4.6) for slots[0 .. n-1], n = ncap or
// min(ncap, *n_live) read on the device. 1 <= ncap <= m.scratch_slots (<= kDraftMaxSlots). Reads the rings (cells with
// tag in [max(lo, P - 2047), p - 1] for a row at P), writes nothing into them. 92 launches up to 4 slots. The NVFP4
// products and the screen run as draft_prod_rows where it measured faster (rows_path in draft.cu: most of them at
// ncap 4 and 8, gate|up and down already at 1), the rest above 4 slots as prod_rows tiles (each weight read once for
// all 8 ncap rows); the candidate selection and rescoring above 4 slots in groups of 32 rows (a few launches more). A
// slot's results have the same bits for any ncap.
cudaError_t draft_round(const DraftModel& m, const DraftRings& rings, const DraftSlot* slots, int ncap,
                        const int* n_live, const DraftOut& out, void* scratch, cudaStream_t stream, bool pdl = true);

// The two halves of draft_round, for timing and tests: the block (writes h) and candidates + walk (reads h).
cudaError_t draft_block(const DraftModel& m, const DraftRings& rings, const DraftSlot* slots, int ncap,
                        const int* n_live, void* scratch, cudaStream_t stream, bool pdl = true);
cudaError_t draft_walk(const DraftModel& m, const DraftSlot* slots, int ncap, const DraftOut& out, void* scratch,
                       cudaStream_t stream, bool pdl = true);

// The drafter's NVFP4 products of 9..kDraftRowsMax f16 rows (rows.cu, README "Many-row products"): y = W x for rows
// i < n (n = ncap, or min(ncap, *n_live) read on the device), every value with the bits of prod() for that row alone
// (any n, any grouping). The rows go through shared memory once per CTA instead of once per weight tile. A matrix of
// more than one K-chain needs `part` (draft_rows_part_bytes(m, ncap) bytes) and `ctr` (one int per 8 tiles of 16
// rows, zero before the first call; every call leaves it zero). One launch, PDL, graph-capturable.
inline constexpr int kDraftRowsMax = 128;
size_t draft_rows_part_bytes(const ProdMatrix& m, int ncap);
cudaError_t draft_prod_rows(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                            const int* n_live, float* part, int* ctr, cudaStream_t stream, bool pdl = true);

// Views into the scratch after a call, for tests (layouts per pass slot s; valid until the next call).
struct DraftDebug {
    const float* h;          // [s][8][2048] final normed rows (B15)
    const int* cand;         // [s][7][16] candidate ids (value desc, id asc)
    const float* un;         // [s][7][16] their head values
    const float* g;          // [s][7][256] hidden_projection of rows 1..7
    const float* path;       // [s][7][16] the walk's score rows (score[e][prev][0..15])
    const float* l0_a1;      // [s][8][2048] layer 0 a' (B3), and layer 0's other values below
    const float* l0_q;       // [s][8][16][128] Q after norm and RoPE
    const float* l0_att;     // [s][8][2048]
    const float* commit_c;   // [row][2048] c of the last commit (C3)
    const float* lattice;    // [s][7][16 pp][16 c] the selector's full lattice: row e's scores given predecessor pp
};
DraftDebug draft_debug(const void* scratch, int slots = kDraftScratchSlots);   // slots: as in draft_scratch_bytes

}  // namespace fp4::kern
