// DSA (sparse multi-query attention with a lightning indexer) of Mistral 5 Nano (docs/nano/03-attention.md): everything
// of one of the 8 attention layers between its input products (wq, wk, wv; indexer wk, weights_proj on x, indexer wq_b
// on LayerNorm(x)) and wo. Caches in caller memory, indexer scores on FP8 tensor cores, exact top-2048, attention.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/nano/profile.h"

namespace fp4::dsa {

// Model sizes (spec 03 section 2; profile.h: Nano or Flash).
inline constexpr int kHeads = profile::kDsaHeads;  // query heads, one key / value head
inline constexpr int kDim = 256;                   // head width of q, k, v
inline constexpr int kQ = kHeads * kDim;           // 4096: q channel h*256 + i; also the output width (input of wo)
inline constexpr int kIdxHeads = profile::kDsaIdxHeads;
static_assert(kIdxHeads == 4 || kIdxHeads == 8, "decode scores: the heads are the 8 columns of the mma B, two per lane t");
inline constexpr int kIdxDim = 128;
inline constexpr int kIq = kIdxHeads * kIdxDim;    // 512: indexer query channel h*128 + i
inline constexpr int kTopK = 2048;                 // a row with pos + 1 <= 2048 attends to every position 0..pos
inline constexpr int kHidden = profile::kDim;      // width of x (index_norm only)

// Attention plan: a row's key list (its selection in ascending position order, or 0..pos) is cut into groups of
// kGroup keys; each group gets its own softmax state, the groups are merged in ascending order. The plan depends only
// on the row's list, so decode (one CTA per group) and prompt (one CTA per row) give the same bits.
inline constexpr int kGroup = 64;
inline constexpr int kMaxGroups = kTopK / kGroup;  // 32
inline constexpr int kHistBins = 4096;             // top 12 bits of a score's order key

// Formats.
enum class Fmt : uint8_t { bf16 = 0, f32 = 1 };     // input rows; f32 values are rounded once to bf16 (the reference)
enum class KvFmt : uint8_t { bf16 = 0, fp8 = 1 };

// Cache rows, one per slot (slot = Row::base + position). Rows 16-byte aligned (kv pointer 16-byte aligned).
//   KV bf16: [K 256 bf16 | V 256 bf16]                                   1,024 B (spec 03 4.6 "BF16")
//   KV fp8:  [K 256 e4m3 | V 256 e4m3 | f32 scales K0 K1 V0 V1]            528 B (spec 4.6 "fp8_ds_mla"): value i of K
//            is code[i] * scale[i / 128], scale = 2^ceil(log2(amax / 448)) over its 128 values (1 if amax = 0)
//   indexer key: 128 e4m3 codes at ikc + slot * 128 and one f32 scale at iks[slot] (spec 4.2, 132 B per slot, kept in
//            two planes so the codes stay 16-byte aligned): kI[i] = code[i] * scale, scale = 2^ceil(log2(max(amax,
//            1e-10) / 448))
inline constexpr size_t kKvRow16 = 1024;
inline constexpr size_t kKvRow8 = 528;
inline constexpr size_t kIdxRow = 128;
inline constexpr size_t kv_row_bytes(KvFmt f) { return f == KvFmt::bf16 ? kKvRow16 : kKvRow8; }

// One row of a launch: a token of the sequence whose position 0 is at cache slot `base`, at position `pos` (< 0: the
// row is skipped: nothing written, no output). The row attends to positions 0..pos of its sequence, itself included;
// all of them must be in the caches when the row's attention runs (append writes the launch's own rows first).
// Device or mapped memory, read on the device: one captured graph serves every round.
struct Row {
    int32_t base;
    int32_t pos;
};
static_assert(sizeof(Row) == 8);

// Work memory of a launch, per row of the row table (rows_cap rows). carve() cuts one block of scratch_bytes() into
// these pieces (256-byte aligned). hist and ccount must be zero before the first launch (cudaMemset of the whole block
// once after allocation); every launch leaves them zero again. One Scratch may serve every layer (the launches of one
// stream run in order). Prompt launches store no scores: their selection recomputes them (dsa.cu, section "scores").
struct Scratch {
    uint8_t* iq = nullptr;     // [rows][512] indexer queries, e4m3 codes (per head a power-of-two scale, folded into iw)
    float* iw = nullptr;       // [rows][4] head weights: bf16(weights_proj x) * 1/sqrt(512) * query scale of the head
    float* scores = nullptr;   // [min(rows, 64)][ld_scores] decode: index scores I(t, s), s = 0..pos (pos >= 2048)
    int ld_scores = 0;         // >= ctx_cap, a multiple of 4
    uint32_t* hist = nullptr;  // [rows][4096] score histograms (zero between launches)
    uint32_t* bitmap = nullptr; int ld_bitmap = 0;   // [min(rows, 64)][ld_bitmap] decode: selected positions as bits
    uint32_t* cand = nullptr;  // [rows][kCandCap][2] candidates at the cut (order key, position)
    uint32_t* ccount = nullptr;   // [rows] candidate counters (zero between launches)
    int32_t* sel = nullptr;    // [rows][2048] the selected positions of a row with pos >= 2048, ascending
    float* part = nullptr;     // [min(rows, 64)][32][kPartFloats] split attention: per group O [16][256], m [16], l [16]
    uint32_t* stats = nullptr; // [4] (tests): rows selected, rows that needed refine passes over all scores (prompt:
                               // further passes, summed over the rows), rows whose cut fell on equal scores, largest
                               // first-bin count (prompt: first candidate list) (atomics; never reset)
    // Added for prompt selection without stored scores (carve sets them; bmax shares the memory of scores).
    uint32_t* bmax = nullptr;  // [rows][ld_bmax] prompt: per row the largest order key of every block of 1..32 keys
    int ld_bmax = 0;
    uint32_t* ystate = nullptr;   // [rows][16] prompt: selection state of the row between passes
    // Added for lever 26: true (carve): hist and ccount are kept zero between launches as above; false (carve_prompt,
    // prompt launches only): nothing is kept, the threshold kernel zeroes each row's counter and histogram itself.
    bool zeroed = true;
};
// A CTA of the prompt's attention holds 16 heads. Only where that is the whole row (Nano) can it write the row's codes
// (Layer::q8, a4); with more heads (Flash: 32, two CTAs a row) prompt() refuses them and the caller quantizes out16.
inline constexpr bool kRowCodes = kHeads == 16;
inline constexpr int kPartFloats = kQ + 2 * kHeads;   // 4,128
inline constexpr int kCandCap = 6144;   // candidates of a cut kept in shared memory (more: another pass)
inline constexpr int kSplitRows = 64;   // decode: at most this many rows (scores, bitmap, part sized for it)
inline constexpr int kMaxCtx = 1 << 24; // ctx_cap of a prompt launch at most this
size_t scratch_bytes(int rows_cap, int ctx_cap);
Scratch carve(void* base, int rows_cap, int ctx_cap);
// A scratch for prompt launches only (lever 26): no decode share (f32 scores, bitmap, split-attention parts; prompt()
// then never splits) and no stats; a row's block maxima and its candidate list share one piece (the maxima are dead
// once lk has found the threshold, before pass 2 lists). It need not be zero before a launch: lk zeroes each row's
// counter (and its histogram), so it can live in memory other kernels use between launches. About 74 KB per row up to
// 384K keys, against scratch_bytes' 107 KB.
size_t prompt_scratch_bytes(int rows_cap, int ctx_cap);
Scratch carve_prompt(void* base, int rows_cap, int ctx_cap);

// Optional timing marks: the launchers record ev[i] after their i-th kernel (tests only; breaks PDL overlap). Recorded
// as external events, so a captured graph records them too.
struct Marks {
    cudaEvent_t ev[6] = {};
    int n = 0;   // events available
};

// Everything one layer's launch touches. Row r is row r of every [rows][..] buffer and of the row table. Strides in
// elements of the buffer's own type. q/k/v may point into one stacked [rows][4608] product, ik/iw into another.
// Alignment: q rows 8-byte aligned (f32) / 4-byte (bf16); k, v, ik, iq, iw any.
struct Layer {
    Fmt in = Fmt::f32;           // element type of q, k, v, ik, iq, iw
    const void* q = nullptr;   int ld_q = 0;    // wq x                       [rows][4096]
    const void* k = nullptr;   int ld_k = 0;    // wk x                       [rows][256]
    const void* v = nullptr;   int ld_v = 0;    // wv x                       [rows][256]
    const void* ik = nullptr;  int ld_ik = 0;   // indexer.wk x               [rows][128]  (raw, before k_norm)
    const void* iq = nullptr;  int ld_iq = 0;   // indexer.wq_b LayerNorm(x)  [rows][512]  (see index_norm)
    const void* iw = nullptr;  int ld_iw = 0;   // indexer.weights_proj x     [rows][4]
    const uint16_t* k_norm_w = nullptr;         // indexer.k_norm.weight [128], bf16 bits
    const uint16_t* k_norm_b = nullptr;         // indexer.k_norm.bias [128], bf16 bits
    // Caches of this layer (spec 03 4.6), slot = Row::base + position.
    KvFmt kv_fmt = KvFmt::bf16;
    uint8_t* kv = nullptr;       // [slots][kv_row_bytes(kv_fmt)]
    uint8_t* ikc = nullptr;      // [slots][128] indexer key codes
    float* iks = nullptr;        // [slots] indexer key scales
    // Output o = [o_0; ...; o_15], the input of wo: out16 set: bf16(o) (RN) there, else f32 o in out (if set).
    uint16_t* out16 = nullptr;  int ld_out16 = 0;
    float* out = nullptr;       int ld_out = 0;
    // q8 set (prompt only): also the W8A8 group codes of bf16(o), as kern/prod's prod8g_quantize would write them
    // (q8g.cuh): codes [rows][ld_q8] bytes in group order, scales xs8 [rows][kQ / 32]. Rows 2-byte aligned.
    int8_t* q8 = nullptr;       int ld_q8 = 0;
    float* xs8 = nullptr;
    // a4 set (prompt only, the one-CTA form: not when prompt_split; not with q8): also the A4 rows of bf16(o), two
    // NVFP4 terms with one unit per row, as kern/prod's prod_a4_quantize would write them (a4p.cuh): rows [rows][ld_a4]
    // bytes (ld_a4 >= kQ + kQ / 8, a multiple of 16; rows 16-byte aligned), units a4u[rows]. The CTA holds the whole
    // row, so the unit's amax is a CTA reduction (src/nano lever 47).
    uint8_t* a4 = nullptr;      int ld_a4 = 0;
    float* a4u = nullptr;
    Scratch sc;
    Marks* marks = nullptr;
};

// Launches. Graph-capturable, no allocation. ctx_cap >= pos + 1 of every row (sizes the grids: CTAs past a row's
// context exit at once). pdl: programmatic stream serialization; every kernel triggers its dependents at the start
// and runs griddepcontrol.wait before it reads anything.
//
// append: writes K, V (bf16, or fp8 with kv_fmt) and the indexer key (bf16 -> LayerNorm(k_norm) -> bf16 -> e4m3 with
//         a power-of-two scale) of every live row at slot base + pos, and the FP8 indexer query + head weights of rows
//         with pos >= 2048 into the scratch. decode and prompt call it first; alone it fills caches (no output). With
//         L.iq null it writes no query (rows whose attention nobody needs: then any number of rows, the scratch untouched).
// decode: rows_cap <= 64 rows, any mix of sequences (rows of one sequence: a speculative window, each row scored on
//         its own). append, indexer scores (one row per CTA, histogram fused), top-2048 in two steps (a filter over
//         many CTAs per row: definite positions to a bitmap, the cut's bin to a candidate list; then one CTA per row
//         cuts the candidates and lists the bitmap), attention with one CTA per 64-key group, merge. Marks: append,
//         score, filter, cut, attend, merge.
// prompt: rows that all share one base (a prompt chunk of one sequence, any positions). append; selection without
//         stored scores: pass 1 (32 rows per CTA, keys read once per tile) keeps per row the maximum of every block of
//         1..32 keys, their 2048th largest is a threshold; pass 2 recomputes the scores and lists the keys at or above
//         it (rows of at most kCandCap keys: all keys), one CTA per row cuts the list exactly; a row with more than
//         kCandCap listed keys narrows the cut by a histogram and takes another pass (at most 6 in all). Attention with
//         one CTA per row (or per group when rows_cap is small). The same bits as decode, row for row. Marks: append,
//         pass 1 + threshold, pass 2, cuts and further passes, attend (+ merge when split).
// Two live rows of one launch must not have the same slot.
// prompt's attention form: true when it splits (few rows and a scratch with split parts: one CTA per group, then a
// merge), false for one CTA per row. Callers that ask for Layer::a4 check it first.
inline bool prompt_split(int rows_cap, const Scratch& sc) { return rows_cap < 24 && sc.part; }
cudaError_t append(const Layer& L, const Row* rows, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t decode(const Layer& L, const Row* rows, int rows_cap, int ctx_cap, cudaStream_t s, bool pdl = true);
cudaError_t prompt(const Layer& L, const Row* rows, int rows_cap, int ctx_cap, cudaStream_t s, bool pdl = true);

// The indexer's query input (spec 03 4.3): out = bf16(LayerNorm(x; q_input_norm.weight, .bias, eps 1e-6)), x and out
// [rows][3072] bf16, FP32 statistics. The engine runs it before the wq_b product.
cudaError_t index_norm(const uint16_t* x, int ld_x, const uint16_t* w, const uint16_t* b, uint16_t* out, int ld_out,
                       int rows, cudaStream_t s, bool pdl = true);

// Tests (lever 48): the FP8 attend's decode of e4m3 codes against the cvt path it replaced, every code pair at scales
// 2^-140 .. 2^20. counts (device, 2 words): [0] bf16x2 registers that differ (must be 0), [1] cases on the fast path.
cudaError_t kv8_decode_check(uint32_t* counts, cudaStream_t s);

}   // namespace fp4::dsa
