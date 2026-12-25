// weights.h - Mistral 5 Nano's weights on the GPU, one copy each (AGENTS): the BF16 trunk as shipped (the GDP and DSA
// input products fused by placement: their tensors lie back to back, one product each), the routed experts converted
// at load from MXFP4 to NVFP4 in kern/prod's fragment order, the token embedding in pinned mapped host memory.
// Options trunk8 / head8: the block linears / the head as kern/prod K8 (int8 rows, f32 row scale); trunk4: block linears
// as NVFP4 (K3: E2M1 codes, an E4M3 scale per 16 values, one f32 scale2 per matrix), by group and block, before trunk8
// for the linears it covers. Both quantized at load from BF16 staged in batches of at most PlanOptions::stage_batch
// bytes (the BF16 is not kept; the staging buffer is freed after the load); trunk4 matrices held by a calibrated side
// file (trunk4_file) are read from it instead, their BF16 not at all. Option mtp: the MTP draft head (docs/nano/07), its
// experts beside the trunk's, its linears K8 / NVFP4 too. Vision and the MXFP8 qscales are not read.
// Every DSA layer (and the MTP head's attention) has its lightning indexer: indexer.wk | weights_proj fused by
// placement, wq_b, the norms; BF16 always (small, and they decide the selection).
//
// Use:  auto plan = nano::make_plan(dir);                          // headers only
//       auto arena = gpu::Arena::create(plan->device_bytes() + rest);
//       auto w = nano::load(std::move(*plan), *arena, stream);     // reads everything
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/gpu/arena.h"
#include "src/gpu/system_memory.h"
#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"
#include "src/load/loader.h"
#include "src/nano/profile.h"
#include "src/nano/hold.h"
#include "src/nano/vq_load.h"
#include "src/nano/vq_moe.h"
#include "src/model/model.h"
#include "src/nano/config.h"
#include "src/nano/head_screen.h"

namespace fp4::nano {

// A read of the streams (01 4.2): a[s] = bf16(sigmoid(read_logit[s])) as float, then RMSNorm with `norm`.
struct ReadW {
    float a[3] = {};
    const uint16_t* norm = nullptr;
};
// A write (01 4.3): R[s] = bf16(u g[s] + R[s] k[s]).
struct WriteW {
    float g[3] = {}, k[3] = {};
};

// A linear map of BF16 rows: BF16 as shipped (kern/prod K0), K8 (int8 rows + f32 row scale) with trunk8 / head8, or
// NVFP4 (K3) with trunk4. The K3 product reads f16 rows: linear() rounds the BF16 rows into the weights' f16 scratch
// first (f16(bf16 value): exact in f16's normal range), unless the producer wrote them so (h16).
struct Linear {
    kern::ProdMatrix bf{};      // BF16, or NVFP4 (bf.fmt) with trunk4
    kern::K8Matrix k8{};
    uint16_t* h16 = nullptr;    // trunk4: the f16 row scratch, shared by all NVFP4 linears (one stream at a time)
    size_t h16_elems = 0;
    // ref_mx8 (PlanOptions): a BF16 linear the release serves as MXFP8; its weights were rounded so at load, and
    // linear() rounds its input rows so (mx8ref.h) into h16 (with ref_mx8 a bf16 scratch) before the BF16 product
    bool mx8 = false;
    bool is8() const noexcept { return k8.w != nullptr; }
    bool is4() const noexcept { return bf.fmt == kern::WFmt::nvfp4; }
    int rows() const noexcept { return is8() ? k8.M : bf.M; }
};
// y[r][0..M) = W x16[r] for n >= 1 rows (ldx % 8 == 0, 16-byte aligned): BF16 rows, or with h16 rows already in the f16
// form an NVFP4 matrix reads (pass m.is4(): sqrelu's f16 output). Every row has the bits
// it has alone, so prompt chunks and decode steps agree. Graph-capturable, no allocation.
cudaError_t linear(const Linear& m, const uint16_t* x16, int ldx, float* y, int ldy, int n, cudaStream_t s, bool h16 = false);
// K8 products of more rows than this run on kern/prod's int8 tiles instead of 32-row passes over the weights (the same
// bits): 32, or NIBBLER_NANO_K8_LOOP (lever 15)
int k8_loop_rows();

struct GdpW {
    Linear in;                  // [kGdpIn][kDim]: wq | wk | wv | wo_gate | w_decay | w_beta
    Linear wo;                  // [kDim][kGdpGate]
    const uint16_t* q_conv = nullptr;   // [3072][4]
    const uint16_t* k_conv = nullptr;   // [9216][4]
    const uint16_t* v_conv = nullptr;   // [4608][4]
    const uint16_t* a_log = nullptr;    // [24]
    const uint16_t* dt_bias = nullptr;  // [24]
    const uint16_t* o_norm = nullptr;   // [1536]
};

struct DsaW {
    Linear in;                  // [kDsaIn][kDim]: wq | wk | wv
    Linear wo;                  // [kDim][4096]
    // The lightning indexer (03 4.2-4.4, kern/dsa): keys for every token, queries for rows past 2,048 tokens.
    Linear idx_in;              // [132][3072]: indexer.wk (128) | indexer.weights_proj (4), on x
    Linear idx_q;               // indexer.wq_b [512][3072], on LayerNorm(x)
    const uint16_t* idx_qn_w = nullptr;   // q_input_norm [3072]
    const uint16_t* idx_qn_b = nullptr;
    const uint16_t* idx_kn_w = nullptr;   // k_norm [128]
    const uint16_t* idx_kn_b = nullptr;
};

struct MoeW {
    Linear gate;                // [512][3072], f32 out (BF16 always: small, and it decides the experts)
    const float* bias = nullptr;   // router_biases [512]
    Linear down;                // [768][3072]
    Linear up;                  // [3072][768]
    const uint16_t* lnorm = nullptr;   // routed_expert_norm [768]
    Linear sh_w1;               // [4096][3072]
    Linear sh_w2;               // [3072][4096]
    // Expert e: w1 codes at codes + e kExpertCodes, w2 at + kExpertMatCodes; scales likewise (kExpertScales).
    uint8_t* codes = nullptr;
    uint8_t* scales = nullptr;
    float* scale2 = nullptr;           // device [512][2] (w1, w2)
    std::vector<float> scale2_host;    // the same, host
    int w1_chains = 1, w2_chains = 1;
    k::VqLayer vq{};                   // Flash: the hVQ experts (vq_moe.h); codes, scales, scale2 stay null
    // expert_s2 (dims.h kExpertS2): scales holds expert e's 2-bit form at e kExpertS2 instead, esc the escape table
    // (shared by all layers). w1() / w2() are not NVFP4 matrices then.
    bool s2 = false;
    const uint8_t* esc = nullptr;
    // moe_sparse: the dead-unit mask, device [512][kExpertAliveWords] (dims.h): a unit whose 768 w2 codes are all +-0
    // adds exactly 0 to every output, so decode's w1 writes its h as 0 and sparse w2 never lists it (nullptr: none)
    const uint32_t* alive = nullptr;
    // experts_host (PlanOptions::experts_host): device [512], expert e's codes address (GPU share or pinned mapped host
    // memory); codes is nullptr then. nullptr: every expert at codes + e kExpertCodes.
    const uint8_t* const* ctab = nullptr;
    kern::ProdMatrix w1(int e) const;
    kern::ProdMatrix w2(int e) const;
};

struct DenseW {
    Linear w1;                  // [12288][3072]
    Linear w2;                  // [3072][12288]
};

// The MTP draft head (07 section 4): one single-stream DSA + latent-MoE block on [RMSNorm(embedding) ; RMSNorm(h)].
struct MtpW {
    const uint16_t* norm_e = nullptr;       // mtp_norm_e [3072]
    const uint16_t* norm_h = nullptr;       // mtp_norm_h [3072]
    Linear proj;                            // mtp_linear [3072][6144]: columns 0..3071 the embedding, then h
    const uint16_t* attn_norm = nullptr;    // attention_norm [3072]
    const uint16_t* short_norm = nullptr;   // shortcut_moe_pre_norm [3072]: the routed branch reads the block input
    const uint16_t* ffn_norm = nullptr;     // ffn_norm [3072]: the shared expert's input
    const uint16_t* out_norm = nullptr;     // mtp_norm [3072]
    DsaW attn;                              // in = wq | wk | wv, wo; no indexer (contexts up to 2,048)
    MoeW moe;
};

struct BlockW {
    ReadW mix_read;
    WriteW mix_write;
    ReadW short_read;   // MoE blocks
    ReadW ffn_read;     // blocks with an FFN
    WriteW ffn_write;
};

// trunk4 groups (PlanOptions::trunk4): which block linears are NVFP4.
inline constexpr unsigned kT4Gdp = 1;       // GDP fused input wq | wk | wv | wo_gate | w_decay | w_beta, and wo
inline constexpr unsigned kT4Dsa = 2;       // DSA fused input wq | wk | wv, and wo (not the indexer)
inline constexpr unsigned kT4Dense = 4;     // dense FFN w1, w2
inline constexpr unsigned kT4Shared = 8;    // shared expert w1, w2
inline constexpr unsigned kT4Latent = 16;   // routed_expert_down_proj, routed_expert_up_proj
inline constexpr unsigned kT4Mtp = 32;      // the MTP head's linears (mtp_linear, attention, shared, latent)
inline constexpr unsigned kT4All = 63;
// "1" / "all": every group; "0" / "none" / "": none; else names joined by commas (gdp, dsa, dense, shared, latent,
// mtp). -1 for an unknown name.
int parse_trunk4(std::string_view text);
std::string trunk4_text(unsigned groups);   // "all", "none" or the names
// trunk4 block filter (PlanOptions::trunk4_skip): bit b = block b (0..39). "" / "none": 0; else block numbers and
// ranges joined by commas ("0-2,12,13,38-39"). -1 for anything else.
long long parse_blocks(std::string_view text);
std::string blocks_text(uint64_t mask);     // "none" or the list, ranges joined

// One matrix quantized at load: K8 (trunk8 / head8) or NVFP4 (trunk4). Its BF16 rows are staged from tensor `first` on
// (a fused group's tensors back to back) and quantized into its region at `offset`: K8 codes then row scales; NVFP4
// codes then E4M3 scales (kern/prod fragment order), scale2 entry `index` of the scale table.
enum class QFmt : uint8_t { k8, nvfp4 };
struct QMat {
    std::string first;
    QFmt fmt = QFmt::k8;
    int M = 0, K = 0;           // the quantized rows
    uint64_t offset = 0;
    int index = 0;              // NVFP4: its scale table entry
    bool from_file = false;     // NVFP4 from the trunk4 side file (not staged, its BF16 not read)
};
// A tensor of a matrix taken from the trunk4 side file: rows `rows` of QMat `mat` (in member order), the byte offsets
// of its codes U8 [rows][K/2], scales F8_E4M3 [rows][K/16] and scale2 F32 in the file.
struct T4Part {
    int mat = 0, rows = 0;
    uint64_t codes = 0, scales = 0, scale2 = 0;
};
// Rows [row0, row0 + rows) of QMat `mat` (all of it, but for a single-tensor K8 matrix larger than a batch), staged at
// `stage` of the staging buffer while its pass runs.
struct QJob {
    int mat = 0, row0 = 0, rows = 0;
    uint64_t stage = 0;
};
// Read passes: chunks [chunk0, chunk1), then quantize jobs [job0, job1). Pass 0 reads everything not staged.
struct Pass {
    uint32_t chunk0 = 0, chunk1 = 0, job0 = 0, job1 = 0;
    uint32_t x0 = 0, x1 = 0;   // expert_s2: the expert slots whose E8M0 scales this pass stages (2 kExpertMatMx each)
};

// The basis file of the reduced head screen (PlanOptions::head_basis).
Result<void> read_head_basis(const std::filesystem::path& file, HeadBasis& b);

struct PlanOptions {
    int first_block = 0, end_block = profile::kBlocks;
    int head = -1;          // 1: the head after any end block (truncated model), 0: never, -1: with the last block
    bool trunk8 = false;    // the block linears as K8 (GDP and DSA in/out, dense FFN, shared expert, latent down/up)
    bool head8 = false;     // the output head as K8
    // head_screen (needs head8; head_screen.h): the K8 head in pinned mapped host memory (its exact rows), on the
    // device an NVFP4 screen of its values and a bound per id (0.45 GB instead of the head's 0.81)
    bool head_screen = false;
    // head_screen in the reduced dimensions of this basis file (head_screen.h "Reduced"; not exact). Empty: the exact screen
    std::filesystem::path head_basis;
    unsigned trunk4 = 0;    // kT4* groups as NVFP4 (before trunk8 for those)
    uint64_t trunk4_skip = 0;  // trunk4: blocks (bit b = block b) left out: their linears as without trunk4 (the MTP head is no block)
    // trunk4: a calibrated side file (tools/w4cal/nano_w4cal.py; safetensors, per tensor <name>.weight U8 [N][K/2]
    // with column 2j in the low nibble of byte j, .weight_scale F8_E4M3 [N][K/16], .weight_scale_2 F32 []). An NVFP4
    // matrix whose tensors are all in it takes its values from there (a fused group's scale2 must agree); the others
    // are rounded at load as without it. Empty: none.
    std::filesystem::path trunk4_file;
    bool t4_search = true;     // trunk4: per block the E4M3 scale of least squared error among RTN's and its neighbours
    int h16_rows = 4096;       // trunk4: rows of the f16 scratch at K = 4,096 (linear() runs longer inputs in pieces)
    uint64_t stage_batch = 512ull << 20;   // staging per read pass (a larger single matrix gets a pass of its own)
    bool mtp = false;       // the MTP draft head (needs block 0 and the head)
    // moe_sparse (moe_sparse.h): every routed expert's w2 re-laid unit-major after the load (the w2 products read only
    // the hidden units in use; the forward pass must run with ForwardOptions::moe_sparse)
    bool moe_sparse = false;
    // Flash (profile.h): the routed experts from the hVQ release's parts in this folder (vq_load.h), with their
    // residuals where the release has them (vq_residual) or R13 everywhere
    std::filesystem::path vq_dir;
    bool vq_residual = true;
    // residuals only for the experts this file marks: one byte (0 / 1) per [expert layer][expert], the MTP head's layer
    // last (tools/flash/hot_experts.py writes it). Empty: every expert the release has one for. Needs vq_residual.
    std::filesystem::path vq_hot;
    // expert_s2 (needs moe_sparse; lever 61, dims.h kExpertS2): the experts' scales as 2-bit steps over a base per row
    // (59,392 bytes per expert instead of 393,216), every weight its value without the option
    bool expert_s2 = false;
    // experts_host (lever 58; needs expert_s2): this many bytes of routed-expert codes (whole experts, kExpertCodes
    // each) in pinned mapped host memory instead of the GPU share, the least chosen first by expert_rank.inc (the
    // trunk's experts; the MTP head's stay). The same codes and kernels, read from elsewhere. 0: none.
    uint64_t experts_host = 0;
    // Quality references (lever 59, src/nano README "A second quality reference"; tests/nano/kl.cpp), never served:
    // ref_mx8: the release as Mistral serves it. Every BF16 linear with a qscale_weight in the checkpoint (DSA wq | wk |
    // wv and wo, indexer wq_b, dense w1 / w2, shared w1 / w2, the MTP head's) rounded at load to E4M3 per 32 values with
    // the scale rule all 40.8 M qscales follow (the smallest 2^e >= amax / 448; tools/nano/qscale_rule.py), kept as bf16
    // values (exact), and its input rows rounded so at run time (Linear::mx8); Forward also rounds the routed experts'
    // f16 inputs (x and h) so. With kv8 that is the release's numerics up to the order of the sums. BF16 trunk only
    // (not with trunk8 / trunk4); prompt rows only (Forward refuses decode steps and the prompt-row options).
    bool ref_mx8 = false;
    // kplan_alt: every BF16 matrix with another K-plan (prod.h: half the chains, 1 -> 2): the same products summed in
    // another order, so the reference against itself gives the noise floor of the KL numbers.
    bool kplan_alt = false;
};

// Everything decided before a byte of weights is read.
struct Plan {
    std::filesystem::path dir;
    Config config;
    model::TensorIndex index;
    std::vector<load::Placed> placed;   // per tensor of `index`
    std::vector<load::Region> regions;
    std::vector<load::Chunk> chunks;
    std::vector<load::Piece> pieces;
    std::vector<Pass> passes;
    uint32_t max_pieces = 0;
    uint32_t r_dense = 0, r_codes = 0, r_scales = 0, r_scale2 = 0, r_embed = 0;
    static constexpr uint32_t kNone = 0xFFFFFFFFu;
    uint32_t r_esc = kNone;   // expert_s2: the escape table (its E8M0 scales as shipped go through the staging buffer)
    uint32_t r_alive = kNone; // moe_sparse: the experts' dead-unit mask (MoeW::alive), made from the unit-major w2 codes
    // quantized linears: BF16 staging (outside the arena, freed after the load), K8 weights, NVFP4 weights, the NVFP4
    // scale table (per matrix: amax bits, scale2), the f16 row scratch of the NVFP4 products
    uint32_t r_stage = kNone, r_k8 = kNone, r_q4 = kNone, r_q4s = kNone, r_h16 = kNone;
    HeadBasis basis;                        // head_basis, read by make_plan
    uint32_t r_k8h = kNone, r_hs = kNone;   // head_screen: the K8 head (mapped host), the screen (device)
    uint32_t r_vq = kNone, r_vqt = kNone;   // Flash: the hVQ experts, their pointer tables (device)
    vq::Placement vq;                       // Flash: where each part's tensors go
    // experts_host: the cold experts' codes (mapped host), the codes table MoeW::ctab (device [expert slots])
    uint32_t r_hcodes = kNone, r_ctab = kNone;
    // experts_host: per expert slot where its codes lie, in r_codes or (kHostCodes set) in r_hcodes, kExpertCodes
    // apart; empty: slot order in r_codes
    std::vector<uint32_t> code_at;
    static constexpr uint32_t kHostCodes = 0x80000000u;
    int host_experts = 0;
    std::vector<QMat> qmats;
    std::vector<QJob> qjobs;
    int n_q4 = 0;                          // NVFP4 matrices
    bool t4_search = true;
    uint64_t t4_skip = 0;                  // PlanOptions::trunk4_skip
    std::filesystem::path t4_file;         // PlanOptions::trunk4_file
    std::vector<T4Part> t4_parts;          // the side file's tensors in use, by matrix
    int n_t4_file = 0;                     // NVFP4 matrices from the side file
    int first_block = 0, end_block = 0;   // blocks [first, end) are loaded (0, 40 = the model; less for a test)
    bool head = false;                    // the final read and the output head are loaded
    int moe_first = 0, moe_layers = 0;    // their MoE layers: Block::moe in [moe_first, moe_first + moe_layers)
    bool mtp = false;                     // the MTP head is loaded; its experts are expert layer moe_layers
    bool moe_sparse = false;              // PlanOptions::moe_sparse: the experts' w2 unit-major
    // hold.h: weights another process keeps on the GPU. trunk: every region but the experts', their tables, the staging and
    // the f16 scratch, one after the other (mapped ones too: nothing on the host reads them). hold_fill: this process is
    // the holder and fills held_trunk from the disk, without the experts.
    std::string trunk_key, experts_key, hot_key;   // hot_key: PlanOptions::vq_hot's part of experts_key
    std::shared_ptr<hold::Block> held_trunk, held_experts;
    bool hold_fill = false;
    bool in_trunk(size_t region) const {
        return region != r_stage && region != r_h16 && region != r_vq && region != r_vqt && regions[region].bytes > 0 && regions[region].where != load::Where::skip;
    }
    uint64_t trunk_bytes() const;
    bool expert_s2 = false;               // PlanOptions::expert_s2
    bool ref_mx8 = false, kplan_alt = false;   // PlanOptions::ref_mx8, kplan_alt
    int expert_layers() const noexcept { return moe_layers + (mtp ? 1 : 0); }
    uint32_t slots = 24, in_flight = 16, block_bytes = 4u << 20;
    uint64_t device_bytes() const;   // in the arena (the staging region is not)
    uint64_t stage_bytes() const;    // the staging buffer (the largest pass's), allocated during the load only
    uint64_t mapped_bytes() const;
    // all the pinned host memory load() takes, kept until the arena ends: the mapped regions, the read ring
    // (slots x block_bytes), its piece tables and the expert counters
    uint64_t pinned_bytes() const;
    uint64_t read_bytes() const;
};

// A block range other than [0, 40) reads only those blocks' weights, the embedding only with block 0 and the final
// norm and head only with block 39: for tests of a slice of the model (fed the reference's streams before it) when
// the whole model does not fit beside other GPU work or takes too long to load. head = 1 loads the head after any
// end block (a truncated model: meaningless tokens, but the whole engine path runs; engine tests), 0 never, -1 auto.
Result<Plan> make_plan(const std::filesystem::path& dir, int first_block = 0, int end_block = profile::kBlocks, int head = -1);
Result<Plan> make_plan(const std::filesystem::path& dir, const PlanOptions& options);

struct LoadStats {
    double total_s = 0, io_s = 0, mapped_alloc_s = 0, experts_s = 0;
    double stage_s = 0;                  // the staged passes: their reads and the quantization
    uint64_t stage_bytes = 0, k8_bytes = 0, q4_bytes = 0;   // the staging buffer (freed), the K8 and NVFP4 weights
    int stage_passes = 0;
    int t4_file_mats = 0;                // NVFP4 matrices from the trunk4 side file, its bytes read, the time
    uint64_t t4_file_bytes = 0;
    double t4_file_s = 0;
    uint64_t read_bytes = 0, device_bytes = 0, mapped_bytes = 0;
    uint64_t expert_blocks = 0;          // NVFP4 blocks of all routed experts
    uint64_t inexact_blocks = 0;         // blocks whose E8M0 scale lay below E4M3's range under scale2 (re-rounded)
    uint64_t changed_codes = 0;          // codes those re-roundings changed
    double units_s = 0;                  // moe_sparse: the w2 re-layout
    double vq_s = 0;                     // Flash: the hVQ parts' pass (reads and copies)
    uint64_t vq_read = 0;                // its bytes read
    uint64_t s2_escapes = 0;             // expert_s2: escape entries (threads of 8 w2 outputs with a span over 3)
    std::vector<uint32_t> dead_units;    // moe_sparse: per expert layer (the MTP head's last) units with all-zero w2 codes
    int host_experts = 0;                // experts_host: experts whose codes are in pinned mapped host memory
};

class Weights {
public:
    Config config;
    std::vector<BlockW> blocks;   // per block of config.blocks; filled for [first_block(), end_block())
    int first_block() const noexcept { return plan_.first_block; }
    int end_block() const noexcept { return plan_.end_block; }
    bool complete() const noexcept { return plan_.first_block == 0 && plan_.end_block == static_cast<int>(config.blocks.size()); }
    bool has_head() const noexcept { return plan_.head; }
    bool has_mtp() const noexcept { return plan_.mtp; }
    bool has_screen() const noexcept { return screen.bound != nullptr || screen.reduced(); }
    bool w2_units() const noexcept { return plan_.moe_sparse; }   // the experts' w2 unit-major (moe_sparse.h)
    bool expert_s2() const noexcept { return plan_.expert_s2; }   // the experts' scales in the 2-bit form (dims.h)
    bool ref_mx8() const noexcept { return plan_.ref_mx8; }       // the reference stage ref_mx8 (PlanOptions)
    std::vector<GdpW> gdp;
    std::vector<DsaW> dsa;
    std::vector<MoeW> moe;
    std::vector<DenseW> dense;
    const uint16_t* embed = nullptr;        // mapped host, device-visible [262144][3072]
    Linear head;                            // output [262144][3072] (head_screen: K8 in mapped host memory)
    HeadScreen screen;                      // head_screen: the head's NVFP4 screen and bounds (device)
    ReadW final_read;
    MtpW mtp;                               // has_mtp()
    LoadStats stats;

    const load::Region& region(uint32_t i) const { return plan_.regions[i]; }
    const Plan& plan() const noexcept { return plan_; }
    // Device address of a tensor (nullptr if not loaded).
    const void* ptr(std::string_view name) const;

private:
    friend Result<std::unique_ptr<Weights>> load(Plan&& plan, gpu::Arena& arena, cudaStream_t stream);
    Plan plan_;
};

Result<std::unique_ptr<Weights>> load(Plan&& plan, gpu::Arena& arena, cudaStream_t stream);

// experts_host: the RAM left free beyond all the pinned memory. Pinned pages cannot be paged out, so pinning close to
// the free RAM leaves Windows paging everything else instead of failing the start.
inline constexpr uint64_t kExpertsHostKeep = 4ull << 30;
// The check load() makes before it pins anything with experts_host (and --plan with the same figures): empty when
// `pinned` bytes (host_codes of them the cold experts' codes) and kExpertsHostKeep fit in what the system can pin now
// (the RAM it can hand over, within the GPU's shared segment), else why not. Unified memory: empty (the start's fit
// counts the pinned memory there).
std::string experts_host_short(const SystemMemory& m, uint64_t pinned, uint64_t host_codes);

}  // namespace fp4::nano
