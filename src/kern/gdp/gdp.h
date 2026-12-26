// GDP (Gated DeltaProduct) mixer core of Mistral 5 Nano (docs/nano/02-gdp.md): everything of a GDP layer between its
// input projections (wq, wk, wv, wo_gate, w_decay, w_beta) and its output projection wo. Causal conv + SiLU, q/k L2
// norm, gates, three delta-rule updates per token, the read, the gated RMSNorm; per-sequence state in caller memory.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::gdp {

// Model sizes (spec 02 section 2). Key heads = value heads, no pairing.
inline constexpr int kHeads = 24;
inline constexpr int kDk = 128;                    // key / query head width
inline constexpr int kDv = 64;                     // value head width
inline constexpr int kUpd = 3;                     // delta-rule updates per token (Householder count)
inline constexpr int kTaps = 4;
inline constexpr int kQ = kHeads * kDk;            // 3072: q channel h*128 + i
inline constexpr int kK = kHeads * kUpd * kDk;     // 9216: k channel (h*3 + j)*128 + i (head-major, then update)
inline constexpr int kV = kHeads * kUpd * kDv;     // 4608: v channel (h*3 + j)*64 + d
inline constexpr int kZ = kHeads * kDv;            // 1536: gate logits z, channel h*64 + d; also the output width
inline constexpr int kA = kHeads;                  // 24: decay logits a[h]
inline constexpr int kB = kHeads * kUpd;           // 72: beta logits b[h*3 + j]
inline constexpr int kConv = kQ + kK + kV;         // 16896 conv channels: q 0.. | k 3072.. | v 12288..
inline constexpr int kOut = kZ;                    // 1536: the input of wo

// State of one layer for one sequence, in caller memory (zero before the sequence's first token):
//   S    [24][64][128] f32: head h, value dim d, key dim i (spec 02 step 6, "value dim x key dim")
//   hist [3][16896] bf16 bits right after S: the raw conv inputs (q | k | v channels, rounded to bf16) of the three
//        tokens before the next one, hist[0] oldest, hist[2] newest
inline constexpr size_t kStateS = (size_t)kHeads * kDv * kDk;              // 196,608 floats (768 KiB)
inline constexpr size_t kHistElems = 3 * (size_t)kConv;                    // 50,688 bf16 (99 KiB)
inline constexpr size_t kStateFloats = kStateS + kHistElems / 2;           // 221,952 floats
inline constexpr size_t kStateBytes = kStateFloats * 4;                    // 887,808 B; 32 layers 28,409,856 B

// Format of the projection rows handed in. Either way every value is used as bf16: f32 rows are rounded once (RN)
// when read, the reference's rounding point of the projections (spec 02 step 1), so bf16 and f32 rows of the same
// values give the same bits.
enum class Fmt : uint8_t { bf16 = 0, f32 = 1 };

// Lazy commit (decode and window launches; src/nano README "GDP lazy commit"). A staged row holds the bf16 bits of the
// projection values a row's state update reads: q | k | v at their conv channels (kConv), then a (kA), then b (kB); no
// z, which only the output needs. A pending row is replayed from its staged row (conv, gates, norms, the three
// updates; no read, no output) with the row's own arithmetic, so the state after the replay has the bits the row gave
// when it ran first.
inline constexpr int kStageRow = kConv + kA + kB;  // 16,992 bf16: the least Layer::ld_stage
inline constexpr int32_t kPendStore = 1;          // Pend::flags: S and hist after the replay into the read state

// Per launch row (decode) or sequence (window), host-written, read before the PDL wait with `early`.
struct Pend {
    int32_t row0;    // staged row of the first pending row
    int32_t nrows;   // pending rows, replayed before the launch's own rows (0: none)
    int32_t put;     // staged row for the launch's row 0 of this sequence (row j at put + j); < 0: not staged
    int32_t flags;   // kPendStore: after the replay, S and hist into the sequence's own state (in place)
};
static_assert(sizeof(Pend) == 16);

// Weights of one layer as stored in the checkpoint (BF16 bits), device pointers.
struct Weights {
    const uint16_t* q_conv;    // attention.q_conv1d.weight [3072][4], tap 3 multiplies the current token
    const uint16_t* k_conv;    // attention.k_conv1d.weight [9216][4]
    const uint16_t* v_conv;    // attention.v_conv1d.weight [4608][4]
    const uint16_t* a_log;     // attention.decay.A_log [24]
    const uint16_t* dt_bias;   // attention.decay.dt_bias [24]
    const uint16_t* o_norm;    // attention.o_norm.weight [1536]
};

// Everything one layer's kernel touches. Row r is row r of every [rows][..] buffer. Strides are in elements of the
// buffer's own type. q/k/v may point into one stacked [rows][16896] product (q = m, k = m + 3072, v = m + 12288, one
// stride), z, a, b likewise into other stacked buffers. Rows of q, k, v, z must start 16-byte aligned (pointer 16-byte
// aligned, stride x element size a multiple of 16: the kernel stages them with 16-byte cp.async); a, b: no alignment.
struct Layer {
    Weights w;
    Fmt in = Fmt::bf16;            // element type of q, k, v, z, a, b
    const void* q;  int ld_q;      // wq x      [rows][3072]
    const void* k;  int ld_k;      // wk x      [rows][9216]
    const void* v;  int ld_v;      // wv x      [rows][4608]
    const void* z;  int ld_z;      // wo_gate x [rows][1536]
    const void* a;  int ld_a;      // w_decay x [rows][24]
    const void* b;  int ld_b;      // w_beta x  [rows][72]
    float* state_base;             // this layer's state block of state index 0 (16-byte aligned)
    size_t state_stride;           // floats from one state index to the next (kStateFloats, or x layers if slot-major);
                                   // a multiple of 4
    // Output, the input of wo: n = rmsnorm(o * silu(z)) * o_norm. out16 set: bf16(n) (RN, the reference's rounding)
    // there; else f32 n in out (if set). Rows 4-byte (out16) / 8-byte (out) aligned, strides even.
    uint16_t* out16 = nullptr;  int ld_out16 = 0;
    float* out = nullptr;       int ld_out = 0;
    // q8 set (prompt forms only): also the W8A8 group codes of bf16(n), as kern/prod's prod8g_quantize would write them
    // (q8g.cuh): codes [rows][ld_q8] bytes in group order, scales xs8 [rows][kOut / 32]; a head's 64 values are one
    // 64-value step, lanes 16 i .. 16 i + 15 of the gated norm's warp its group i. Rows 2-byte aligned.
    int8_t* q8 = nullptr;       int ld_q8 = 0;
    float* xs8 = nullptr;
    float* o_debug = nullptr;   int ld_o = 0;   // optional [rows][1536]: o before the gated norm, f32 (tests)
    bool round_o = true;           // o rounded to bf16 before the gate (reference, spec 02 step 7 / 9.3); false: f32
    // false: the kernel reads the row table, S and hist only after griddepcontrol.wait. true: before it (overlaps the
    // state load with the previous kernel's tail); legal only if the table is host-written before the launch and no
    // kernel that writes this layer's state can still be running in the same graph launch. With `pend` the replay
    // (and its kPendStore store) also runs before the wait: the staged rows must come from an earlier launch.
    bool early = false;
    // Lazy commit (decode and window only; null: none): pend[blockIdx.y] (device or mapped) says which staged rows to
    // replay first and where the launch's own rows go; rows at stage + r * ld_stage (ld_stage >= kStageRow, rows
    // 16-byte aligned). A CTA replays and stages only its own head's channels, so a sequence's own rows may overwrite
    // its pending rows (the replay has read them by then).
    uint16_t* stage = nullptr;  int ld_stage = 0;
    const Pend* pend = nullptr;
    // Row arrivals for a4_follow (prompt forms only, with out16; null: none): once head h's 64 values of row r are in
    // out16, done[r] += 1 (release, GPU scope), so a row is complete at kHeads. The split kernel counts a tile's rows
    // when its gated-norm warp starts the next tile's (the stores have long landed, so the fence has little to wait for),
    // the last tile's at its end. Every word of the launch's rows must be 0 at its start: a4_follow sets them back.
    unsigned* done = nullptr;
    // Prompt forms: a sequence with fewer than rows_min or more than rows_max rows is left alone (as with nrows = 0), so
    // two launches over one table can each take their sequences (prompt, then prompt_chunked).
    int rows_min = 0, rows_max = 0x7fffffff;
};

// One sequence of a prompt launch: rows row0 .. row0 + nrows - 1 are consecutive tokens of the sequence whose state
// is at state_base + state * state_stride. nrows = 0: nothing (its CTAs exit). Device or mapped memory.
struct Seq {
    int32_t row0;
    int32_t nrows;
    int32_t state;
    int32_t pad;
};
static_assert(sizeof(Seq) == 16);

// Launches. Graph-capturable, no allocation. pdl: launch with programmatic stream serialization; the kernels trigger
// their dependents at the start and execute griddepcontrol.wait before reading any input (and, with early = false,
// the table and the state), every CTA before it exits. The state is read and written in place.
//
// decode: rows_cap rows, row r is ONE new token of the sequence whose state index is row_state[r] (device or mapped
//         memory, read on the device, so one captured graph serves every round); row_state[r] < 0: row r is skipped
//         (no output, no state touched). Two live rows must not share a state index.
// prompt: per Seq with nrows > 0, its rows in order: conv over (hist, earlier rows), the three updates per token, the
//         output per row; S and hist written once at the end. Several sequences per launch; they must not share a
//         state index. Same arithmetic as decode: a prompt of T rows gives the bits of T single-row decode steps.
// window: prompt, but the state after row r (S and hist) goes to state index row_out[r] (r the launch's row, device or
//         mapped memory; < 0: not stored) and nothing is written back to the sequence's own state. A sequence's read
//         state may be one of its rows' targets (every CTA reads its part before it writes); two rows must not share
//         a target, nor a row target another live sequence's read state. For speculative decoding: a verified window
//         leaves the state after each of its rows, and the caller keeps the one after the last accepted row.
// Layer::pend (decode, window): first the sequence's Pend::nrows staged rows are replayed on its state (no output,
//         nothing stored but with kPendStore: then S and hist go to its own state), then its own rows run as above
//         (decode stores in place at the end, so the replayed rows are in it); Pend::put >= 0 also stages the own
//         rows. A window entry with nrows = 0 and pending rows only replays (a flush: with kPendStore).
//
// prompt runs prompt_split (unless NIBBLER_GDP_SPLIT=0 at the first call: prompt_cta). Both give the same bits:
// prompt_split: a cluster of 2 CTAs of 320 threads per (head, sequence), each owning half the value rows of S[h]
//         (grid 48 x max_seqs, 91,568 B dynamic shared memory per CTA). The prompt form.
// prompt_cta: one CTA per (head, sequence), decode's kernel (grid 24 x max_seqs). For tests and comparisons.
// prompt_chunked: the recurrence 16 tokens at a time on the tensor cores (one CTA per (head, sequence), 384 threads,
//         77,632 B of dynamic shared memory; README "Chunked form"). Not decode's bits: f16 operands, f32 sums and
//         state; hist is exact. A sequence's chunks start at its row0, so the values depend on where a prompt is cut.
//         Everything else as prompt (rows of any count, q8, done, early, rows_min / rows_max).
cudaError_t decode(const Layer& L, const int32_t* row_state, int rows_cap, cudaStream_t s, bool pdl = true);
cudaError_t prompt(const Layer& L, const Seq* seqs, int max_seqs, cudaStream_t s, bool pdl = true);
cudaError_t prompt_split(const Layer& L, const Seq* seqs, int max_seqs, cudaStream_t s, bool pdl = true);
cudaError_t prompt_cta(const Layer& L, const Seq* seqs, int max_seqs, cudaStream_t s, bool pdl = true);
cudaError_t prompt_chunked(const Layer& L, const Seq* seqs, int max_seqs, cudaStream_t s, bool pdl = true);
cudaError_t window(const Layer& L, const Seq* seqs, int max_seqs, const int32_t* row_out, cudaStream_t s, bool pdl = true);

// a4_follow (src/nano lever 47's GDP half): the A4 rows of a prompt launch's out16 rows, as kern/prod's prod_a4_quantize
// writes them (prod.h: a4_row_bytes(kOut) bytes at q + r * ldq, unit u[r]; ldq >= 1,728, ldq % 16 == 0), each row while
// the launch still runs. Launch it on the prompt launch's stream right after it (prompt, prompt_split or prompt_cta,
// with Layer::done = done), with the same seqs and max_seqs and no other work in between. With pdl it starts once every
// CTA of the prompt launch has started (they trigger at their start), so it never takes an SM the prompt launch still
// needs; each of its CTAs (one warp) takes every ctas-th row of the launch (sequences in table order), waits until
// done[r] == kHeads (relaxed polls with a growing sleep, then an acquire fence), quantizes the row and sets done[r]
// back to 0. Every CTA executes griddepcontrol.wait before it exits, so it completes after the prompt launch (its
// state stores included). Without pdl it runs after the prompt launch: the same bytes. The overlap needs a CUDA graph:
// launched on a stream (eagerly) the follower starts only when the prompt launch has ended, PDL or not (nsys, this
// machine, 2026-12-24), so src/nano captures the two into a graph per launch. ctas: 0 = 48; smem: dynamic shared memory
// per CTA (none used; -1 = default: 4 KB, so beside a split CTA's 91,568 B one fits per SM).
cudaError_t a4_follow(const uint16_t* out16, int ld_out16, uint8_t* q, int ldq, float* u, unsigned* done, const Seq* seqs,
                      int max_seqs, cudaStream_t s, bool pdl = true, int ctas = 0, int smem = -1);

}   // namespace fp4::gdp
