// weights.cpp - where every Nano tensor goes and the read loop that puts it there. Rules, in order:
//   vision_*, patch_merger, pre_mm_projector_norm, *.qscale_weight,           not read
//   mtp_* (unless the mtp option)
//   tok_embeddings                                                           mapped host (one row per token)
//   [mtp_]layers.m.experts.e.w{1,2}.weight                                    device, fragment order (kern/prod)
//   layers.m.experts.e.w{1,2}.weight_scale                                    device, E8M0 as shipped into the first
//                                                                             half of the NVFP4 scale slot (expert.cu
//                                                                             rewrites it in place)
//   GDP wq | wk | wv | wo_gate | w_decay | w_beta, DSA (and MTP) wq | wk | wv, device, back to back (one product each)
//   and indexer.wk | indexer.weights_proj
//   everything else                                                           device, as stored, 256-aligned
// Linears quantized at load (trunk8 / head8 K8, trunk4 NVFP4) are staged instead: their BF16 rows into a staging
// buffer, a pass of reads at a time (at most stage_batch bytes), each pass followed by the quantization of its matrices
// into their regions; the staging buffer is freed after the last pass. trunk4 matrices held by the side file
// (trunk4_file, calibrated values) are read from it after that, laid out on the host; their BF16 is not read.
// Reads: unbuffered 4 MiB blocks (src/load ReadQueue) into a ring of pinned mapped buffers, one conversion kernel per
// block (convert.cu: 16-bit units, since most tensors of these shards lie at offsets of 2 mod 4), as src/load does for
// Qwen.
#include "src/nano/weights.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>

#ifndef _WIN32
#include <fcntl.h>
#endif

#include "src/gpu/gpu.h"
#include "src/json/json.h"
#include "src/kern/prod/mx8.h"
#include "src/load/reader.h"
#include "src/nano/convert.h"
#include "src/nano/dims.h"
#include "src/nano/expert.h"
#include "src/nano/moe_sparse.h"
#include "src/nano/mx8ref.h"

namespace fp4::nano {

namespace {

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

constexpr uint64_t kAlign = 256;
constexpr uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) & ~(a - 1); }

bool eat(std::string_view& s, std::string_view prefix) {
    if (!s.starts_with(prefix)) return false;
    s.remove_prefix(prefix.size());
    return true;
}

bool eat_int(std::string_view& s, int& out) {
    auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    if (r.ec != std::errc() || r.ptr == s.data()) return false;
    s.remove_prefix(static_cast<size_t>(r.ptr - s.data()));
    return true;
}

bool skipped(std::string_view n, bool mtp) {
    return n.starts_with("vision_encoder.") || n.starts_with("vision_language_adapter.") || n.starts_with("patch_merger.") ||
           n.starts_with("pre_mm_projector_norm.") || (n.starts_with("mtp_") && !mtp) || n.ends_with(".qscale_weight");
}

constexpr int kMtpLayer = -2;   // parse_expert's layer for the MTP head's experts

// "layers.m.experts.e.w{1,2}.weight[_scale]" -> m, e, w (0, 1), scale; "mtp_layers.0.experts..." -> kMtpLayer
bool parse_expert(std::string_view s, int& layer, int& expert, int& w, bool& scale) {
    if (eat(s, "mtp_layers.0.")) layer = kMtpLayer;
    else if (!eat(s, "layers.") || !eat_int(s, layer) || !eat(s, ".")) return false;
    if (!eat(s, "experts.") || !eat_int(s, expert)) return false;
    if (eat(s, ".w1.")) w = 0;
    else if (eat(s, ".w2.")) w = 1;
    else return false;
    if (s == "weight") scale = false;
    else if (s == "weight_scale") scale = true;
    else return false;
    return true;
}

bool is_shape(const model::TensorInfo& t, model::DType d, std::initializer_list<int64_t> dims) {
    if (t.dtype != d || t.ndim != dims.size()) return false;
    int i = 0;
    for (int64_t x : dims)
        if (t.shape[i++] != x) return false;
    return true;
}

uint32_t add_region(Plan& p, std::string tag, load::Where where, uint64_t bytes) {
    p.regions.push_back(load::Region{std::move(tag), where, bytes, nullptr, nullptr});
    return static_cast<uint32_t>(p.regions.size() - 1);
}

// The loader's piece table per read buffer, page-rounded, and its expert counters: pinned mapped beside the read ring
// (load() takes them, Plan::pinned_bytes counts them).
uint32_t piece_table_bytes(uint32_t max_pieces) {
    return static_cast<uint32_t>((std::max<uint32_t>(max_pieces, 1) * sizeof(load::GpuPiece) + 4095) & ~4095u);
}
constexpr uint32_t kExpertCounterBytes = 4096;

// experts_host: the trunk's routed experts as MoE layer x 512 + expert, the least chosen first (tools/nano/expert_rank.py
// from nano_expert_use's record of the App's writing and prose tests, more code and other languages).
constexpr uint16_t kExpertRank[] = {
#include "src/nano/expert_rank.inc"
};
static_assert(profile::kFlash || std::size(kExpertRank) == static_cast<size_t>(kMoeLayers) * kExperts);   // Nano's ranking

// The region of a quantized matrix: K8 or NVFP4; with head_screen the K8 head's own (pinned mapped host memory).
uint32_t qregion(const Plan& p, const QMat& q) {
    if (q.fmt != QFmt::k8) return p.r_q4;
    return p.r_k8h != Plan::kNone && q.first == "output.weight" ? p.r_k8h : p.r_k8;
}

uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);   // round to nearest even (no NaN here)
    return static_cast<uint16_t>(u >> 16);
}
float bf16_value(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }


}  // namespace

// head_basis: "HBS1", int32 K, d, 0, mean f32 [K], Bw and Bx bf16 [d][K] (tools/head_basis.py).
Result<void> read_head_basis(const std::filesystem::path& file, HeadBasis& b) {
    std::ifstream f(file, std::ios::binary);
    char magic[4] = {};
    int32_t h[3] = {};
    f.read(magic, 4).read(reinterpret_cast<char*>(h), 12);
    if (!f || std::memcmp(magic, "HBS1", 4) != 0 || h[0] != kDim || h[1] < 256 || h[1] % 256 || h[1] > kDim / 2)
        return fail("head_basis {}: not a basis of {} dimensions", file.string(), kDim);
    const size_t n = static_cast<size_t>(h[1]) * kDim;
    b.mean.resize(kDim), b.bw.resize(n), b.bx.resize(n);
    f.read(reinterpret_cast<char*>(b.mean.data()), kDim * 4).read(reinterpret_cast<char*>(b.bw.data()), static_cast<std::streamsize>(n * 2));
    f.read(reinterpret_cast<char*>(b.bx.data()), static_cast<std::streamsize>(n * 2));
    if (!f || f.peek() != std::ifstream::traits_type::eof()) return fail("head_basis {}: wrong size", file.string());
    b.d = h[1];
    return {};
}

uint64_t Plan::device_bytes() const {
    uint64_t sum = 0;
    for (size_t i = 0; i < regions.size(); ++i)
        if (regions[i].where == load::Where::device && i != r_stage && !(held_trunk && in_trunk(i)) && !(held_experts && i == r_vq) &&
            !(hold_fill && (i == r_vq || i == r_vqt)))
            sum = align_up(sum, kAlign) + regions[i].bytes;
    return align_up(sum, kAlign);
}

uint64_t Plan::trunk_bytes() const {
    uint64_t sum = 0;
    for (size_t i = 0; i < regions.size(); ++i)
        if (in_trunk(i)) sum = align_up(sum, kAlign) + regions[i].bytes;
    return align_up(sum, kAlign);
}

uint64_t Plan::stage_bytes() const { return r_stage == kNone ? 0 : regions[r_stage].bytes; }

// K8 products of 33 rows and more on the int8 tensor-core tiles (the bits of the 1..32-row loop, kern/prod k8.h): the
// default of 64 ran 33..64 rows as two passes over the weights, so a decode step of 33 rows (a copy window of 32
// drafts) took 66.9 ms against 53.1 for 32 rows, and 64 rows 90.8 against 80.3 for 65 on the tiles (nano_rows, the
// App's formats; lever 15, README "Wide copy windows"). NIBBLER_NANO_K8_LOOP=<rows> at the first product: the loop up
// to that many rows instead (64: as before), for A B runs.
int k8_loop_rows() {
    static const int rows = [] {
        const char* v = std::getenv("NIBBLER_NANO_K8_LOOP");
        return v && *v ? std::clamp(std::atoi(v), 32, 1 << 20) : 32;
    }();
    return rows;
}

cudaError_t linear(const Linear& m, const uint16_t* x16, int ldx, float* y, int ldy, int n, cudaStream_t s, bool h16) {
    if (m.is8()) return kern::prod8_rows(m.k8, x16, ldx, y, ldy, n, nullptr, s, true, nullptr, kern::Prod8RowsLaunch{k8_loop_rows()});
    if (m.mx8) {   // ref_mx8: the rows as MXFP8 values into the scratch first, in pieces of what it holds
        const int K = m.bf.K, piece = static_cast<int>(std::min<size_t>(m.h16_elems / static_cast<size_t>(K), static_cast<size_t>(n)));
        if (piece < 1) return cudaErrorInvalidValue;
        for (int r0 = 0; r0 < n; r0 += piece) {
            const int rows = std::min(piece, n - r0);
            cudaError_t e = mx8_rows(false, x16 + static_cast<size_t>(r0) * ldx, ldx, m.h16, K, K, rows, s);
            if (e == cudaSuccess) e = kern::prod_rows(m.bf, kern::XFmt::x16, m.h16, K, y + static_cast<size_t>(r0) * ldy, ldy, rows, nullptr, s);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }
    if (!m.is4()) return kern::prod_rows(m.bf, kern::XFmt::x16, x16, ldx, y, ldy, n, nullptr, s);
    if (h16) return kern::prod_rows(m.bf, kern::XFmt::x16, x16, ldx, y, ldy, n, nullptr, s);
    // f16 rows of the BF16 values into the scratch, in pieces of what it holds (each row its own bits whatever the
    // piece, A1)
    const int K = m.bf.K, piece = static_cast<int>(std::min<size_t>(m.h16_elems / static_cast<size_t>(K), static_cast<size_t>(n)));
    if (piece < 1) return cudaErrorInvalidValue;
    for (int r0 = 0; r0 < n; r0 += piece) {
        const int rows = std::min(piece, n - r0);
        cudaError_t e = kern::prod_round_rows_bh(kern::XFmt::x16, x16 + static_cast<size_t>(r0) * ldx, ldx, m.h16, K, K, rows, nullptr, s);
        if (e == cudaSuccess) e = kern::prod_rows(m.bf, kern::XFmt::x16, m.h16, K, y + static_cast<size_t>(r0) * ldy, ldy, rows, nullptr, s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

int parse_trunk4(std::string_view text) {
    if (text == "1" || text == "all") return static_cast<int>(kT4All);
    if (text.empty() || text == "0" || text == "none") return 0;
    static constexpr std::pair<std::string_view, unsigned> names[] = {{"gdp", kT4Gdp},       {"dsa", kT4Dsa},       {"dense", kT4Dense},
                                                                      {"shared", kT4Shared}, {"latent", kT4Latent}, {"mtp", kT4Mtp}};
    unsigned g = 0;
    while (!text.empty()) {
        const size_t comma = text.find(',');
        const std::string_view name = text.substr(0, comma);
        const auto it = std::find_if(std::begin(names), std::end(names), [&](const auto& x) { return x.first == name; });
        if (it == std::end(names)) return -1;
        g |= it->second;
        text = comma == std::string_view::npos ? std::string_view() : text.substr(comma + 1);
    }
    return static_cast<int>(g);
}

std::string trunk4_text(unsigned g) {
    if ((g & kT4All) == kT4All) return "all";
    std::string s;
    const char* names[] = {"gdp", "dsa", "dense", "shared", "latent", "mtp"};
    for (int i = 0; i < 6; ++i)
        if (g & (1u << i)) s += (s.empty() ? "" : ",") + std::string(names[i]);
    return s.empty() ? "none" : s;
}

long long parse_blocks(std::string_view text) {
    if (text.empty() || text == "none") return 0;
    uint64_t m = 0;
    while (!text.empty()) {
        const size_t comma = text.find(',');
        std::string_view item = text.substr(0, comma);
        int a = -1, b = -1;
        if (!eat_int(item, a)) return -1;
        b = a;
        if (eat(item, "-") && !eat_int(item, b)) return -1;
        if (!item.empty() || a < 0 || b < a || b >= kBlocks) return -1;
        for (int i = a; i <= b; ++i) m |= 1ull << i;
        text = comma == std::string_view::npos ? std::string_view() : text.substr(comma + 1);
    }
    return static_cast<long long>(m);
}

std::string blocks_text(uint64_t m) {
    std::string s;
    for (int i = 0; i < 64; ++i) {
        if (!(m >> i & 1)) continue;
        int j = i;
        while (j + 1 < 64 && (m >> (j + 1) & 1)) ++j;
        s += (s.empty() ? "" : ",") + (j > i ? std::format("{}-{}", i, j) : std::format("{}", i));
        i = j;
    }
    return s.empty() ? "none" : s;
}

uint64_t Plan::mapped_bytes() const {
    uint64_t sum = 0;
    if (held_trunk) return 0;
    for (const load::Region& r : regions)
        if (r.where == load::Where::mapped) sum += r.bytes;
    return sum;
}

uint64_t Plan::pinned_bytes() const {
    return mapped_bytes() + static_cast<uint64_t>(slots) * (block_bytes + piece_table_bytes(max_pieces)) + kExpertCounterBytes;
}

uint64_t Plan::read_bytes() const {
    uint64_t sum = 0;
    if (held_trunk && !hold_fill) return 0;
    for (const load::Chunk& c : chunks) sum += c.bytes;
    return sum;
}

Result<Plan> make_plan(const std::filesystem::path& dir, int first_block, int end_block, int head_opt) {
    PlanOptions o;
    o.first_block = first_block, o.end_block = end_block, o.head = head_opt;
    return make_plan(dir, o);
}

namespace {

// The trunk4 group of a block linear (after "layers.N." or "mtp_layers.0.", and mtp_linear; these are the tensors
// trunk8 stores as K8), 0 for any other tensor (the router gate and the indexer stay BF16). gdp_sub: sublayer -> GDP.
unsigned trunk_group(std::string_view n, const std::vector<char>& gdp_sub) {
    int layer = -1;
    if (n == "mtp_linear.weight") return kT4Mtp;
    const bool mtp = eat(n, "mtp_layers.0.");
    if (!mtp && !(eat(n, "layers.") && eat_int(n, layer) && eat(n, "."))) return 0;
    unsigned g = 0;
    if (n == "attention.wq.weight" || n == "attention.wk.weight" || n == "attention.wv.weight" || n == "attention.wo.weight")
        g = layer >= 0 && layer < kSublayers && gdp_sub[static_cast<size_t>(layer)] ? kT4Gdp : kT4Dsa;
    else if (n == "attention.wo_gate.weight" || n == "attention.w_decay.weight" || n == "attention.w_beta.weight") g = kT4Gdp;
    else if (n == "ffn.ffn.w1.weight" || n == "ffn.ffn.w2.weight") g = kT4Dense;
    else if (n == "shared_experts.w1.weight" || n == "shared_experts.w2.weight") g = kT4Shared;
    else if (n == "routed_expert_down_proj.weight" || n == "routed_expert_up_proj.weight") g = kT4Latent;
    return g && mtp ? kT4Mtp : g;
}

// Bytes [offset, offset + bytes) of a file, read to `dst` (the span's first byte) of region `region`.
struct Span {
    uint32_t file = 0;
    uint64_t offset = 0, bytes = 0;
    uint32_t region = 0;
    uint64_t dst = 0;
    load::Layout layout = load::Layout::as_stored;
    uint32_t cols = 0;
};

// Read blocks and pieces for `spans`, appended to p.chunks / p.pieces: needed bytes closer than 1 MiB are read as one
// span, spans cut into aligned blocks.
void add_chunks(Plan& p, std::vector<Span>& spans) {
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.file != b.file ? a.file < b.file : a.offset < b.offset; });
    const uint64_t B = p.block_bytes;
    size_t i = 0;
    while (i < spans.size()) {
        const uint32_t f = spans[i].file;
        size_t j = i + 1;
        uint64_t end = spans[i].offset + spans[i].bytes;
        while (j < spans.size() && spans[j].file == f && spans[j].offset <= end + (1u << 20)) end = std::max(end, spans[j].offset + spans[j].bytes), ++j;
        const uint64_t span_start = spans[i].offset & ~4095ull, span_end = align_up(end, 4096);
        size_t k = i;
        for (uint64_t off = span_start; off < span_end; off += B) {
            load::Chunk ch;
            ch.file = f;
            ch.offset = off;
            ch.bytes = static_cast<uint32_t>(std::min(B, span_end - off));
            ch.need = static_cast<uint32_t>(std::min(off + ch.bytes, end) - off);
            ch.first_piece = static_cast<uint32_t>(p.pieces.size());
            while (k < j && spans[k].offset + spans[k].bytes <= off) ++k;
            for (size_t m = k; m < j && spans[m].offset < off + ch.bytes; ++m) {
                const Span& it = spans[m];
                const uint64_t s = std::max(it.offset, off), e = std::min(it.offset + it.bytes, off + ch.bytes);
                if (e <= s) continue;
                p.pieces.push_back(load::Piece{it.region, it.dst, s - it.offset, static_cast<uint32_t>(s - off), static_cast<uint32_t>(e - s),
                                               it.layout, it.cols});
            }
            ch.pieces = static_cast<uint32_t>(p.pieces.size()) - ch.first_piece;
            p.max_pieces = std::max(p.max_pieces, ch.pieces);
            p.chunks.push_back(ch);
        }
        i = j;
    }
}

// The trunk4 side file's header: every NVFP4 matrix whose tensors (members, in row order) are all there - codes U8
// [rows][K/2], scales F8_E4M3 [rows][K/16], scale2 F32 [] each - is marked from_file, its tensors' offsets go to
// t4_parts and its BF16 tensors are not read. A matrix with only some of its tensors there is an error.
Result<void> plan_side_file(Plan& p, const std::vector<std::vector<size_t>>& members) {
    const std::filesystem::path& path = p.t4_file;
#ifdef _MSC_VER
    std::FILE* f = _wfopen(path.c_str(), L"rb");
#else
    std::FILE* f = std::fopen(path.c_str(), "rb");
#endif
    if (!f) return fail("cannot open the trunk4 file {}", path.string());
    uint64_t n = 0;
    std::string text;
    const bool got = std::fread(&n, 8, 1, f) == 1 && n > 0 && n < (1u << 30) && (text.resize(n), std::fread(text.data(), 1, n, f) == n);
    std::fclose(f);
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(path, ec);
    json::Document doc;
    json::ParseOptions po;
    po.max_nodes = 1u << 22;
    if (!got || ec || !doc.parse(text, po) || !doc.root().is_object()) return fail("{}: not a safetensors file", path.string());
    const uint64_t base = 8 + n;
    // dtype, shape and file range of a tensor, if present and inside the file
    auto find = [&](const std::string& name, std::string_view dtype, std::initializer_list<int64_t> shape, uint64_t& at) -> int {
        const json::Value* v = doc.root().find(name);
        if (!v) return 0;
        const json::Value& offs = (*v)["data_offsets"];
        const auto dims = (*v)["shape"].items();
        bool ok = (*v)["dtype"].as_string() == dtype && dims.size() == shape.size() && offs.size() == 2;
        size_t k = 0;
        for (int64_t d : shape) ok = ok && dims[k++].as_int64() == d;
        uint64_t elems = 1;
        for (int64_t d : shape) elems *= static_cast<uint64_t>(d);
        const uint64_t a = ok ? static_cast<uint64_t>(offs[size_t{0}].as_int64()) : 0, b = ok ? static_cast<uint64_t>(offs[size_t{1}].as_int64()) : 0;
        const uint64_t want = elems * (dtype == "F32" ? 4 : 1);
        if (!ok || b - a != want || base + b > size) return -1;
        at = base + a;
        return 1;
    };
    const auto& tensors = p.index.tensors();
    for (size_t qi = 0; qi < p.qmats.size(); ++qi) {
        QMat& q = p.qmats[qi];
        if (q.fmt != QFmt::nvfp4) continue;
        std::vector<T4Part> parts;
        int found = 0;
        for (size_t i : members[qi]) {
            const model::TensorInfo& t = tensors[i];
            const std::string& w = t.name;   // "<name>.weight"
            const int rows = static_cast<int>(t.shape[0]);
            T4Part part{static_cast<int>(qi), rows, 0, 0, 0};
            const int c1 = find(w, "U8", {rows, q.K / 2}, part.codes), c2 = find(w + "_scale", "F8_E4M3", {rows, q.K / 16}, part.scales),
                      c3 = find(w + "_scale_2", "F32", {}, part.scale2);
            if (c1 < 0 || c2 < 0 || c3 < 0 || c1 + c2 + c3 == 1 || c1 + c2 + c3 == 2)
                return fail("{}: {} is there but not as codes U8 {}x{}, scales F8_E4M3 {}x{} and scale2 F32", path.string(), w, rows, q.K / 2, rows,
                            q.K / 16);
            if (c1) ++found, parts.push_back(part);
        }
        if (found == 0) continue;
        if (found != static_cast<int>(members[qi].size()))
            return fail("{}: {} of the {} tensors of the matrix {} (one scale2) are there", path.string(), found, members[qi].size(), q.first);
        q.from_file = true;
        ++p.n_t4_file;
        for (size_t i : members[qi]) p.placed[i] = load::Placed{};   // not read
        p.t4_parts.insert(p.t4_parts.end(), parts.begin(), parts.end());
    }
    return {};
}

}  // namespace

Result<Plan> make_plan(const std::filesystem::path& dir, const PlanOptions& o) {
    int first_block = o.first_block, end_block = o.end_block;
    const int head_opt = o.head;
    Plan p;
    p.dir = dir;
    {
        auto c = load_config(dir / "params.json");
        if (!c) return std::unexpected(c.error());
        p.config = std::move(*c);
        auto idx = model::TensorIndex::open(dir);
        if (!idx) return std::unexpected(idx.error());
        p.index = std::move(*idx);
    }
    const Config& c = p.config;
    const int nb = static_cast<int>(c.blocks.size());
    if (end_block < 1 || end_block > nb) end_block = nb;
    if (first_block < 0 || first_block >= end_block) return fail("block range {}..{} is empty", first_block, end_block);
    p.first_block = first_block;
    p.end_block = end_block;
    const bool head = head_opt < 0 ? end_block == nb : head_opt > 0, embed = first_block == 0;
    p.head = head;
    // the sublayers loaded: [mixer of first, mixer of end) (a dense FFN's index lies before the next block's mixer)
    const int lo = c.blocks[static_cast<size_t>(first_block)].mixer,
              limit = end_block == nb ? kSublayers : c.blocks[static_cast<size_t>(end_block)].mixer;
    p.moe_first = -1;
    for (int b = first_block; b < end_block; ++b)
        if (c.blocks[static_cast<size_t>(b)].ffn == Ffn::moe) {
            if (p.moe_first < 0) p.moe_first = c.blocks[static_cast<size_t>(b)].moe;
            ++p.moe_layers;
        }
    if (p.moe_first < 0) p.moe_first = 0;
    if (o.mtp && (!embed || !head)) return fail("the MTP head needs block 0 and the output head");
    p.mtp = o.mtp;
    p.moe_sparse = o.moe_sparse;
    if (o.expert_s2 && !o.moe_sparse) return fail("expert_s2 needs moe_sparse (its w2 form is the unit-major one)");
    p.expert_s2 = o.expert_s2;
    if (o.ref_mx8 && (o.trunk8 || (o.trunk4 & kT4All)))
        return fail("ref_mx8 rounds the BF16 linears the release serves as MXFP8: not with trunk8 or trunk4");
    p.ref_mx8 = o.ref_mx8;
    p.kplan_alt = o.kplan_alt;
    // Flash: no NVFP4 expert regions (the experts are hVQ, vq_load.h)
    const uint64_t nmoe = profile::kFlash ? 0 : static_cast<uint64_t>(p.expert_layers());
    // experts_host: the coldest trunk experts' codes to the host region, the rest packed in slot order in r_codes
    uint64_t device_experts = nmoe * kExperts;
    if (o.experts_host >= kExpertCodes && p.moe_layers) {
        if (profile::kFlash) return fail("experts_host is for Nano's experts (Flash's are hVQ, vq_load.h)");
        if (!p.expert_s2) return fail("experts_host needs expert_s2 (and moe_sparse)");
        const uint64_t want = std::min<uint64_t>(o.experts_host / kExpertCodes, static_cast<uint64_t>(p.moe_layers) * kExperts);
        std::vector<char> seen(std::size(kExpertRank), 0), cold(static_cast<size_t>(nmoe) * kExperts, 0);
        uint64_t n = 0;
        for (const uint16_t x : kExpertRank) {
            if (x >= seen.size() || seen[x]++) return fail("expert_rank.inc is not a ranking of the {} trunk experts", seen.size());
            const int layer = x / kExperts;
            if (n == want || layer < p.moe_first || layer >= p.moe_first + p.moe_layers) continue;
            cold[static_cast<size_t>(layer - p.moe_first) * kExperts + x % kExperts] = 1, ++n;
        }
        p.code_at.resize(cold.size());
        uint32_t d = 0, h = 0;
        for (size_t s = 0; s < cold.size(); ++s) p.code_at[s] = cold[s] ? (h++ | Plan::kHostCodes) : d++;
        p.host_experts = static_cast<int>(h);
        device_experts = d;
    }
    p.r_dense = add_region(p, "weights: BF16 trunk as stored", load::Where::device, 0);
    p.r_codes = add_region(p, "weights: expert codes (fragment order)", load::Where::device, device_experts * kExpertCodes);
    if (p.host_experts) {
        p.r_hcodes = add_region(p, "host: cold routed experts' codes (lever 58)", load::Where::mapped,
                                static_cast<uint64_t>(p.host_experts) * kExpertCodes);
        p.r_ctab = add_region(p, "weights: routed experts' codes table (lever 58)", load::Where::device, nmoe * kExperts * sizeof(void*));
    }
    if (p.expert_s2) {
        p.r_scales = add_region(p, "weights: expert scales (2-bit steps, lever 61)", load::Where::device, nmoe * kExperts * kExpertS2);
        p.r_esc = add_region(p, "weights: expert scale escapes (lever 61)", load::Where::device, kS2EscMax * kS2EscBytes);
    } else {
        p.r_scales = add_region(p, "weights: expert scales (NVFP4, fragment order)", load::Where::device, nmoe * kExperts * kExpertScales);
    }
    p.r_scale2 = add_region(p, "weights: expert scale2", load::Where::device, nmoe * kExperts * 2 * 4);
    if (p.moe_sparse && nmoe)
        p.r_alive = add_region(p, "weights: experts' dead-unit mask (a bit per hidden unit)", load::Where::device,
                               nmoe * kExperts * kExpertAliveWords * 4);
    p.r_embed = add_region(p, "host: token embedding", load::Where::mapped, 0);
    if constexpr (profile::kFlash) {
        if (o.vq_dir.empty()) return fail("Flash needs the hVQ release's folder (PlanOptions::vq_dir)");
        if (o.moe_sparse) return fail("moe_sparse has no hVQ form");
        // per expert layer the checkpoint layer of its block (the mixer's index, as the MoE tensors carry it)
        std::vector<int> parts;
        for (int el = 0; el < p.moe_layers; ++el)
            for (const Block& b : c.blocks)
                if (b.ffn == Ffn::moe && b.moe == p.moe_first + el) parts.push_back(b.mixer);
        if (p.mtp) parts.push_back(-1);
        if (static_cast<int>(parts.size()) != p.expert_layers()) return fail("hVQ parts: {} layers found, expected {}", parts.size(), p.expert_layers());
        std::vector<std::vector<char>> hot;
        if (!o.vq_hot.empty()) {
            if (!o.vq_residual) return fail("a file of hot experts needs the residuals (not R13 everywhere)");
            std::ifstream f(o.vq_hot, std::ios::binary);
            std::vector<char> all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            // written for the model with its MTP head; without the head the last layer is not used
            const size_t full = static_cast<size_t>(p.moe_layers + 1) * kExperts;
            if (all.size() != full || p.moe_first != 0) return fail("{}: {} bytes, expected {} (every MoE layer and the MTP head's)", o.vq_hot.string(), all.size(), full);
            for (const char c : all)
                if (c != 0 && c != 1) return fail("{}: a mark is neither 0 nor 1", o.vq_hot.string());
            for (size_t li = 0; li < parts.size(); ++li) {
                const auto at = all.begin() + static_cast<std::ptrdiff_t>(li * kExperts);
                hot.emplace_back(at, at + kExperts);
            }
            uint64_t h = 1469598103934665603ull;   // FNV-1a of the marks: held weights must be the same choice (hold.h)
            for (const char c : all) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
            p.hot_key = std::format("|hot {:016x}", h);
        }
        auto vp = vq::place(o.vq_dir, parts, o.vq_residual, hot.empty() ? nullptr : &hot);
        if (!vp) return std::unexpected(vp.error());
        p.vq = std::move(*vp);
        p.r_vq = add_region(p, "weights: hVQ experts (GVQ1 / GVR1 as shipped, E4M3 codebooks)", load::Where::device, p.vq.bytes);
        p.r_vqt = add_region(p, "weights: hVQ expert pointer tables", load::Where::device, p.vq.table_bytes());
    }
    const unsigned t4 = o.trunk4 & kT4All;
    if (o.trunk8 || o.head8 || t4) p.r_stage = add_region(p, "loader: BF16 staging of the quantized linears (freed after the load)", load::Where::device, 0);
    else if (p.expert_s2) p.r_stage = add_region(p, "loader: staging of the experts' E8M0 scales (freed after the load)", load::Where::device, 0);
    if (o.trunk8 || o.head8) p.r_k8 = add_region(p, "weights: K8 linears (int8 rows, row scales)", load::Where::device, 0);
    if (o.head_screen) {   // head_screen.h: the exact K8 rows on the host, the screen and its bounds on the device
        if (!o.head8 || !head) return fail("head_screen needs head8 and the output head");
        p.r_k8h = add_region(p, "host: K8 output head (the head screen's exact rows)", load::Where::mapped, 0);
        // the reduced screen takes the start of the same region, so that held weights fit either way (hold.h)
        p.r_hs = add_region(p, "weights: NVFP4 head screen and bounds", load::Where::device, head_screen_bytes());
        if (!o.head_basis.empty()) FP4_TRY(read_head_basis(o.head_basis, p.basis));
    }
    if (t4) {
        p.r_q4 = add_region(p, "weights: NVFP4 linears (codes, E4M3 scales; fragment order)", load::Where::device, 0);
        p.r_q4s = add_region(p, "weights: NVFP4 linears' amax and scale2", load::Where::device, 0);
        p.r_h16 = add_region(p, "work: f16 rows for the NVFP4 linears", load::Where::device, 0);
    } else if (o.ref_mx8) {   // the same scratch for the MXFP8 rows (linear() runs longer inputs in pieces)
        p.r_h16 = add_region(p, "work: MXFP8 rows of the ref_mx8 linears", load::Where::device,
                             static_cast<uint64_t>(std::max(o.h16_rows, 1)) * 4096 * 2 + kDenseHidden * 2);
    }
    p.t4_search = o.t4_search;
    p.t4_skip = o.trunk4_skip;
    p.t4_file = o.trunk4_file;
    std::vector<char> gdp_sub(kSublayers, 0);
    std::vector<int> block_of(kSublayers, -1);   // tensor layer -> block: mixer and MoE tensors carry the mixer's index, dense the FFN's
    for (size_t bi = 0; bi < c.blocks.size(); ++bi) {
        const Block& b = c.blocks[bi];
        if (b.kind == Mixer::gdp) gdp_sub[static_cast<size_t>(b.mixer)] = 1;
        block_of[static_cast<size_t>(b.mixer)] = static_cast<int>(bi);
        if (b.ffn_sublayer >= 0) block_of[static_cast<size_t>(b.ffn_sublayer)] = static_cast<int>(bi);
    }
    auto t4_skipped = [&](std::string_view n) {   // a tensor of a block trunk4 leaves out
        int layer;
        if (!eat(n, "layers.") || !eat_int(n, layer) || layer < 0 || layer >= kSublayers) return false;
        const int b = block_of[static_cast<size_t>(layer)];
        return b >= 0 && b < 64 && (o.trunk4_skip >> b & 1u);
    };
    // 0: BF16 as stored, 1: K8, 2: NVFP4 (trunk4 before trunk8).
    auto fmt_of = [&](std::string_view n) -> int {
        if (n == "output.weight") return o.head8 ? 1 : 0;
        const unsigned g = trunk_group(n, gdp_sub);
        if (!g) return 0;
        if ((t4 & g) && !t4_skipped(n)) return 2;
        return o.trunk8 ? 1 : 0;
    };

    const auto& tensors = p.index.tensors();
    p.placed.resize(tensors.size());
    std::vector<int> moe_of(kSublayers, -1);
    for (int bi = first_block; bi < end_block; ++bi) {
        const Block& b = c.blocks[static_cast<size_t>(bi)];
        if (b.ffn == Ffn::moe) moe_of[static_cast<size_t>(b.mixer)] = b.moe - p.moe_first;   // slot in the expert regions
    }
    std::vector<uint8_t> filled(static_cast<size_t>(nmoe) * kExperts * 4, 0);
    // expert_s2: the tensors of (slot, w): codes and scales, read by the expert passes instead of pass 0
    std::vector<size_t> s2_scale(p.expert_s2 ? static_cast<size_t>(nmoe) * kExperts * 2 : 0), s2_codes(s2_scale.size());
    // A tensor of a sublayer that is not loaded, or of the head when not all blocks are.
    auto not_loaded = [&](std::string_view n) {
        int layer;
        if (n.starts_with("mtp_")) return !p.mtp;
        if (eat(n, "layers.")) return !eat_int(n, layer) || layer < lo || layer >= limit;
        return n == "tok_embeddings.weight" ? !embed : !head;
    };

    auto place_dense = [&](size_t i) {
        load::Region& r = p.regions[p.r_dense];
        r.bytes = align_up(r.bytes, kAlign);
        p.placed[i] = {p.r_dense, r.bytes, load::Where::device, load::Layout::as_stored, 0};
        r.bytes += tensors[i].bytes;
    };
    // A quantized matrix's tensors go to the staging buffer (their offsets there are set per pass, below).
    std::vector<std::vector<size_t>> members;   // per QMat: its tensors in row order
    auto add_qmat = [&](const std::string& first, int fmt, int M, int K, std::vector<size_t> mem) -> QMat& {
        for (size_t i : mem) p.placed[i] = {p.r_stage, 0, load::Where::device, load::Layout::as_stored, 0};
        QMat q;
        q.first = first, q.fmt = fmt == 2 ? QFmt::nvfp4 : QFmt::k8, q.M = M, q.K = K;
        p.qmats.push_back(std::move(q));
        members.push_back(std::move(mem));
        return p.qmats.back();
    };
    // 1. The fused input products, in block order (then the MTP head's): their tensors back to back (every row is
    // 6,144 bytes, a multiple of the alignment, so nothing is padded between them). Quantized: all of them one matrix.
    for (int bi = first_block; bi < end_block + (p.mtp ? 1 : 0); ++bi) {
        const bool mtp_block = bi == end_block;   // the MTP head's attention is a DSA mixer
        const bool gdp = !mtp_block && c.blocks[static_cast<size_t>(bi)].kind == Mixer::gdp;
        const std::string pre = mtp_block ? std::string("mtp_layers.0.attention.")
                                          : std::format("layers.{}.attention.", c.blocks[static_cast<size_t>(bi)].mixer);
        std::vector<std::string> names;
        if (gdp) names = {"wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"};
        else names = {"wq", "wk", "wv"};
        const int rows_gdp[] = {kGdpQ, kGdpK, kGdpV, kGdpGate, kGdpHeads, kGdpHeads * kGdpUpdates};
        const int rows_dsa[] = {kHeads * kHeadDim, kHeadDim, kHeadDim};
        auto group = [&](const std::vector<std::string>& ns, const int* rows) -> Result<void> {
            int fmt0 = 0, qrows = 0;
            std::vector<size_t> mem;
            for (size_t k = 0; k < ns.size(); ++k) {
                const std::string n = pre + ns[k] + ".weight";
                const model::TensorInfo* t = p.index.find(n);
                if (!t) return fail("tensor {} missing", n);
                if (!is_shape(*t, model::DType::bf16, {rows[k], kDim})) return fail("{} is {} {}", n, model::dtype_name(t->dtype), t->shape_text());
                const size_t i = static_cast<size_t>(t - tensors.data());
                const int f = fmt_of(n);
                if (k == 0) fmt0 = f;
                if (f != fmt0) return fail("{}: a fused group's tensors in different formats", n);
                if (f != 0) {
                    mem.push_back(i);
                    qrows += rows[k];
                    continue;
                }
                const uint64_t before = p.regions[p.r_dense].bytes;
                place_dense(i);
                if (k > 0 && p.placed[i].offset != before) return fail("{} is not adjacent to the tensor before it", n);
            }
            if (qrows) add_qmat(pre + ns[0] + ".weight", fmt0, qrows, kDim, std::move(mem));
            return {};
        };
        FP4_TRY(group(names, gdp ? rows_gdp : rows_dsa));
        if (!gdp) {   // the indexer's two products on x, as one
            const int rows_idx[] = {kIdxDim, kIdxHeads};
            FP4_TRY(group({"indexer.wk", "indexer.weights_proj"}, rows_idx));
        }
    }
    // 2. Everything else.
    for (size_t i = 0; i < tensors.size(); ++i) {
        const model::TensorInfo& t = tensors[i];
        if (p.placed[i].where != load::Where::skip) continue;
        const std::string_view n = t.name;
        if (t.offset % 2 || t.bytes % 2) return fail("tensor {} is not 2-byte aligned in its file", t.name);
        if (skipped(n, p.mtp) || not_loaded(n)) continue;
        int layer, expert, w;
        bool scale;
        if (n == "tok_embeddings.weight") {
            if (!is_shape(t, model::DType::bf16, {kVocab, kDim})) return fail("{} is {} {}", n, model::dtype_name(t.dtype), t.shape_text());
            p.placed[i] = {p.r_embed, 0, load::Where::mapped, load::Layout::as_stored, 0};
            p.regions[p.r_embed].bytes = t.bytes;
        } else if (parse_expert(n, layer, expert, w, scale)) {
            const int el = layer == kMtpLayer ? p.moe_layers : layer >= 0 && layer < kSublayers ? moe_of[static_cast<size_t>(layer)] : -1;
            if (el < 0 || expert < 0 || expert >= kExperts) return fail("unexpected expert tensor {}", n);
            const int64_t R = w ? kLatent : kExpertHidden, K = w ? kExpertHidden : kLatent;
            const uint64_t slot = static_cast<uint64_t>(el) * kExperts + static_cast<uint64_t>(expert);
            bool ok;
            if (!scale) {
                ok = is_shape(t, model::DType::u8, {R, K / 2});
                const uint32_t at = p.code_at.empty() ? static_cast<uint32_t>(slot) : p.code_at[slot];
                const bool host = at & Plan::kHostCodes;
                p.placed[i] = {host ? p.r_hcodes : p.r_codes, (at & ~Plan::kHostCodes) * kExpertCodes + (w ? kExpertMatCodes : 0),
                               host ? load::Where::mapped : load::Where::device, load::Layout::fp4_codes, static_cast<uint32_t>(K)};
                if (p.expert_s2) s2_codes[slot * 2 + static_cast<uint64_t>(w)] = i;
            } else {
                ok = is_shape(t, model::DType::u8, {R, K / 32});
                if (p.expert_s2) {   // staged by the expert passes below (offset set there)
                    p.placed[i] = {p.r_stage, 0, load::Where::device, load::Layout::as_stored, 0};
                    s2_scale[slot * 2 + static_cast<uint64_t>(w)] = i;
                } else
                    p.placed[i] = {p.r_scales, slot * kExpertScales + (w ? kExpertMatScales : 0), load::Where::device,
                                   load::Layout::as_stored, 0};
            }
            if (!ok) return fail("{} is {} {}", n, model::dtype_name(t.dtype), t.shape_text());
            if (filled[slot * 4 + static_cast<uint64_t>(w) * 2 + (scale ? 1 : 0)]++) return fail("{} appears twice", n);
        } else if (const int f = fmt_of(n); f != 0) {
            if (t.dtype != model::DType::bf16 || t.ndim != 2) return fail("{} is {} {}: not a BF16 matrix", n, model::dtype_name(t.dtype), t.shape_text());
            add_qmat(t.name, f, static_cast<int>(t.shape[0]), static_cast<int>(t.shape[1]), {i});
        } else {
            place_dense(i);
        }
    }
    // NVFP4 matrices held by the trunk4 side file: read from it at load, their BF16 tensors not at all.
    if (!o.trunk4_file.empty() && t4) FP4_TRY(plan_side_file(p, members));
    // The quantized matrices' regions (K8 and NVFP4 both need M % 16 == 0 and K % 256 == 0).
    int max_k4 = 0;
    for (QMat& q : p.qmats) {
        const bool k8 = q.fmt == QFmt::k8;
        if (q.M % 16 || q.K % 256) return fail("{}: {}x{} does not fit {}", q.first, q.M, q.K, k8 ? "K8" : "NVFP4");
        load::Region& r = p.regions[qregion(p, q)];
        q.offset = r.bytes = align_up(r.bytes, kAlign);
        if (k8) {
            r.bytes += kern::k8_bytes(q.M, q.K);
        } else {
            r.bytes += static_cast<uint64_t>(q.M) * q.K / 2 + static_cast<uint64_t>(q.M) * q.K / 16;
            q.index = p.n_q4++;
            max_k4 = std::max(max_k4, q.K);
        }
    }
    if (p.n_q4) {
        p.regions[p.r_q4s].bytes = static_cast<uint64_t>(p.n_q4) * 8;
        p.regions[p.r_h16].bytes = std::max<uint64_t>(static_cast<uint64_t>(std::max(o.h16_rows, 1)) * 4096, static_cast<uint64_t>(max_k4)) * 2;
    }
    if (embed && p.regions[p.r_embed].bytes == 0) return fail("the checkpoint has no tok_embeddings");
    for (size_t i = 0; i < filled.size(); ++i)
        if (!filled[i]) return fail("expert tensor missing: MoE layer {} expert {} w{} {}", i / 4 / kExperts, i / 4 % kExperts,
                                    i / 2 % 2 + 1, i % 2 ? "scale" : "codes");

    // Staging passes: the quantized matrices in file order, packed into passes of at most stage_batch bytes (a K8
    // matrix of one tensor larger than that in row slices of whole 16-row tiles: K8 quantizes row by row).
    std::vector<int> order;
    for (size_t q = 0; q < p.qmats.size(); ++q)
        if (!p.qmats[q].from_file) order.push_back(static_cast<int>(q));
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const model::TensorInfo &ta = tensors[members[static_cast<size_t>(a)][0]], &tb = tensors[members[static_cast<size_t>(b)][0]];
        return ta.file != tb.file ? ta.file < tb.file : ta.offset < tb.offset;
    });
    const uint64_t cap = std::max<uint64_t>(o.stage_batch, 1u << 20);
    std::vector<std::vector<QJob>> batches;
    uint64_t fill = 0, stage_max = 0;
    for (int qi : order) {
        const QMat& q = p.qmats[static_cast<size_t>(qi)];
        const uint64_t row_bytes = static_cast<uint64_t>(q.K) * 2;
        int step = q.M;
        if (q.fmt == QFmt::k8 && members[static_cast<size_t>(qi)].size() == 1 && static_cast<uint64_t>(q.M) * row_bytes > cap)
            step = std::max(16, static_cast<int>(cap / row_bytes) / 16 * 16);
        for (int r0 = 0; r0 < q.M; r0 += step) {
            const int rows = std::min(step, q.M - r0);
            const uint64_t bytes = align_up(static_cast<uint64_t>(rows) * row_bytes, kAlign);
            if (batches.empty() || (fill > 0 && fill + bytes > cap)) batches.emplace_back(), fill = 0;
            batches.back().push_back(QJob{qi, r0, rows, fill});
            fill += bytes;
            stage_max = std::max(stage_max, fill);
        }
    }
    // expert_s2: the experts in passes of their own (their scales fill the stage, at least one expert), each pass's
    // scales turned into the 2-bit form right after its read. The codes come along: read in pass 0 they would make it
    // read the scales between them too (gaps under 1 MB are read through) and the scales would be read twice.
    const uint64_t s2_per = p.expert_s2 ? std::max<uint64_t>(1, cap / (2 * kExpertMatMx)) : 0;
    if (p.expert_s2) stage_max = std::max<uint64_t>(stage_max, std::min<uint64_t>(s2_per, nmoe * kExperts) * 2 * kExpertMatMx);
    if (p.r_stage != Plan::kNone) p.regions[p.r_stage].bytes = stage_max;

    // Pass 0 reads everything outside the staging buffer, each later pass its batch's tensors (or row slices).
    std::vector<char> later(tensors.size(), 0);
    for (size_t i : s2_codes) later[i] = 1;
    std::vector<Span> spans;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const load::Placed& pl = p.placed[i];
        if (pl.where != load::Where::skip && pl.region != p.r_stage && !later[i])
            spans.push_back(Span{tensors[i].file, tensors[i].offset, tensors[i].bytes, pl.region, pl.offset, pl.layout, pl.cols});
    }
    add_chunks(p, spans);
    p.passes.push_back(Pass{0, static_cast<uint32_t>(p.chunks.size()), 0, 0});
    for (const std::vector<QJob>& batch : batches) {
        spans.clear();
        Pass ps{static_cast<uint32_t>(p.chunks.size()), 0, static_cast<uint32_t>(p.qjobs.size()), 0};
        for (const QJob& j : batch) {
            const std::vector<size_t>& mem = members[static_cast<size_t>(j.mat)];
            const uint64_t row_bytes = static_cast<uint64_t>(p.qmats[static_cast<size_t>(j.mat)].K) * 2;
            uint64_t at = j.stage;
            if (mem.size() == 1) {   // rows [row0, row0 + rows) of one tensor
                const model::TensorInfo& t = tensors[mem[0]];
                spans.push_back(Span{t.file, t.offset + static_cast<uint64_t>(j.row0) * row_bytes, static_cast<uint64_t>(j.rows) * row_bytes,
                                     p.r_stage, at, load::Layout::as_stored, 0});
                p.placed[mem[0]].offset = at;
            } else {   // a fused group: its tensors back to back
                for (size_t i : mem) {
                    const model::TensorInfo& t = tensors[i];
                    spans.push_back(Span{t.file, t.offset, t.bytes, p.r_stage, at, load::Layout::as_stored, 0});
                    p.placed[i].offset = at;
                    at += t.bytes;
                }
            }
            p.qjobs.push_back(j);
        }
        add_chunks(p, spans);
        ps.chunk1 = static_cast<uint32_t>(p.chunks.size());
        ps.job1 = static_cast<uint32_t>(p.qjobs.size());
        p.passes.push_back(ps);
    }
    for (uint64_t x0 = 0; x0 < s2_scale.size() / 2; x0 += s2_per) {
        const uint64_t x1 = std::min<uint64_t>(x0 + s2_per, s2_scale.size() / 2);
        spans.clear();
        Pass ps{static_cast<uint32_t>(p.chunks.size()), 0, static_cast<uint32_t>(p.qjobs.size()), static_cast<uint32_t>(p.qjobs.size()),
                static_cast<uint32_t>(x0), static_cast<uint32_t>(x1)};
        for (uint64_t k = x0 * 2; k < x1 * 2; ++k) {
            const size_t i = s2_scale[k], ic = s2_codes[k];
            p.placed[i].offset = (k - x0 * 2) * kExpertMatMx;
            spans.push_back(Span{tensors[i].file, tensors[i].offset, tensors[i].bytes, p.r_stage, p.placed[i].offset, load::Layout::as_stored, 0});
            const load::Placed& pc = p.placed[ic];
            spans.push_back(Span{tensors[ic].file, tensors[ic].offset, tensors[ic].bytes, pc.region, pc.offset, pc.layout, pc.cols});
        }
        add_chunks(p, spans);
        ps.chunk1 = static_cast<uint32_t>(p.chunks.size());
        p.passes.push_back(ps);
    }
    if constexpr (profile::kFlash) {   // hold.h
        p.experts_key = std::format("experts|{}|residual {}", o.vq_dir.string(), o.vq_residual) + p.hot_key;
        for (const auto& path : p.vq.paths) p.experts_key += "|" + path.filename().string();
        p.trunk_key = std::format("trunk|{}|blocks {}:{} head {} mtp {}|trunk8 {} head8 {} screen {}|trunk4 {} skip {} file {} search {}", dir.string(),
                                  first_block, end_block, head, o.mtp, o.trunk8, o.head8, o.head_screen, t4, o.trunk4_skip, o.trunk4_file.string(), o.t4_search);
        for (size_t i = 0; i < p.regions.size(); ++i)
            if (p.in_trunk(i)) p.trunk_key += std::format("|{}", p.regions[i].bytes);
        if (const char* e = std::getenv("NIBBLER_NANO_HOLD"); e && *e) {
            for (std::string_view rest = e; !rest.empty();) {
                const size_t q = rest.find(',');
                auto b = hold::Block::attach(std::string(rest.substr(0, q)));
                rest = q == rest.npos ? std::string_view() : rest.substr(q + 1);
                if (!b) return std::unexpected(b.error());
                const std::string& key = (*b)->key();
                if (key == p.trunk_key && (*b)->bytes() >= p.trunk_bytes()) p.held_trunk = std::move(*b);
                else if ((key + "|").starts_with(p.experts_key + "|") && (*b)->bytes() >= p.vq.bytes) p.held_experts = std::move(*b);   // its first layers
                else return fail("the held weights are\n  {}\nthis run needs\n  {}\n  {}", key, p.trunk_key, p.experts_key);
            }
        }
    }
    return p;
}

// ------------------------------------------------------------------------------------------------ MoeW

kern::ProdMatrix MoeW::w1(int e) const {
    return {kern::WFmt::nvfp4, kExpertHidden, kLatent, w1_chains, codes + static_cast<uint64_t>(e) * kExpertCodes,
            scales + static_cast<uint64_t>(e) * kExpertScales, scale2_host[static_cast<size_t>(2 * e)]};
}
kern::ProdMatrix MoeW::w2(int e) const {
    return {kern::WFmt::nvfp4, kLatent, kExpertHidden, w2_chains, codes + static_cast<uint64_t>(e) * kExpertCodes + kExpertMatCodes,
            scales + static_cast<uint64_t>(e) * kExpertScales + kExpertMatScales, scale2_host[static_cast<size_t>(2 * e + 1)]};
}

const void* Weights::ptr(std::string_view name) const {
    const model::TensorInfo* t = plan_.index.find(name);
    if (!t) return nullptr;
    const load::Placed& pl = plan_.placed[static_cast<size_t>(t - plan_.index.tensors().data())];
    if (pl.where == load::Where::skip || pl.region == plan_.r_stage) return nullptr;   // staging: freed after the load
    return static_cast<const uint8_t*>(plan_.regions[pl.region].ptr) + pl.offset;
}

// ------------------------------------------------------------------------------------------------ load

std::string experts_host_short(const SystemMemory& m, uint64_t pinned, uint64_t host_codes) {
    if (m.unified) return {};
    uint64_t avail = m.ram_free;
    if (m.shared_segment) avail = std::min(avail, m.shared_segment > m.shared_used ? m.shared_segment - m.shared_used : 0);
    if (avail >= pinned + kExpertsHostKeep) return {};
    return std::format("--experts-host-gib: {:.1f} GiB of pinned host memory ({:.1f} GiB of it the cold experts) and {:.0f} GiB "
                       "kept free need more than the {:.1f} GiB the system can pin now: ask for fewer GiB or free some RAM",
                       pinned / 1073741824.0, host_codes / 1073741824.0, kExpertsHostKeep / 1073741824.0, avail / 1073741824.0);
}

Result<std::unique_ptr<Weights>> load(Plan&& plan, gpu::Arena& arena, cudaStream_t stream) {
    const auto t0 = Clock::now();
    std::unique_ptr<Weights> w(new Weights());
    w->plan_ = std::move(plan);
    Plan& p = w->plan_;
    LoadStats& st = w->stats;

    const bool held = p.held_trunk && !p.hold_fill;   // nothing of the trunk is read
    uint64_t held_at = 0;
    for (size_t i = 0; i < p.regions.size(); ++i) {
        load::Region& r = p.regions[i];
        if (p.held_trunk && p.in_trunk(i)) {
            held_at = align_up(held_at, kAlign);
            r.ptr = static_cast<uint8_t*>(p.held_trunk->base()) + held_at;
            held_at += r.bytes;
            continue;
        }
        if (p.held_experts && i == p.r_vq) {
            r.ptr = p.held_experts->base();
            continue;
        }
        if (p.hold_fill && (i == p.r_vq || i == p.r_vqt)) continue;
        if (r.where != load::Where::device || r.bytes == 0 || i == p.r_stage) continue;
        auto span = arena.device(r.bytes, 256, r.tag);
        if (!span) return std::unexpected(span.error());
        r.ptr = span->ptr;
        st.device_bytes += r.bytes;
    }
    // The staging buffer of the quantized matrices' BF16 rows lives only for the load (one copy of every weight).
    struct Stage {
        void* ptr = nullptr;
        ~Stage() {
            if (ptr) cudaFree(ptr);
        }
    } stage;
    if (p.stage_bytes() && !held) {
        FP4_CUDA(cudaMalloc(&stage.ptr, p.stage_bytes()));
        p.regions[p.r_stage].ptr = stage.ptr;
        st.stage_bytes = p.stage_bytes();
    }
    if (p.r_k8 != Plan::kNone) st.k8_bytes = p.regions[p.r_k8].bytes;
    if (p.r_q4 != Plan::kNone) st.q4_bytes = p.regions[p.r_q4].bytes;
    // experts_host: the RAM checked before a byte is pinned
    if (p.host_experts) {
        auto m = gpu::system_memory();
        if (!m) return std::unexpected(m.error());
        if (std::string why = experts_host_short(*m, p.pinned_bytes(), p.regions[p.r_hcodes].bytes); !why.empty()) return fail("{}", why);
    }
    for (load::Region& r : p.regions) {
        if (r.where != load::Where::mapped || r.bytes == 0 || p.held_trunk) continue;
        auto span = arena.mapped(r.bytes, r.tag);
        if (!span) return std::unexpected(span.error());
        r.ptr = span->dev;
        r.host = span->host;
        st.mapped_bytes += r.bytes;
    }
    st.mapped_alloc_s = seconds(t0, Clock::now());

    // The read ring and the piece tables (pinned mapped: the disk writes the ring, the GPU reads both).
    const uint32_t buffers = p.slots, block = p.block_bytes, in_flight = std::min(p.in_flight, p.slots);
    const uint32_t table_bytes = piece_table_bytes(p.max_pieces);
    auto ring = arena.mapped(static_cast<size_t>(buffers) * block, "loader: read ring");
    if (!ring) return std::unexpected(ring.error());
    auto tables = arena.mapped(static_cast<size_t>(buffers) * table_bytes, "loader: piece tables");
    if (!tables) return std::unexpected(tables.error());
    auto counters = arena.mapped(kExpertCounterBytes, "loader: expert counters");
    if (!counters) return std::unexpected(counters.error());
    std::memset(counters->host, 0, kExpertCounterBytes);
    std::vector<std::filesystem::path> files(p.index.files().begin(), p.index.files().end());
    auto queue = load::ReadQueue::open(files, buffers);
    if (!queue) return std::unexpected(queue.error());
    std::vector<cudaEvent_t> events(buffers, nullptr);
    struct EventGuard {
        std::vector<cudaEvent_t>& e;
        ~EventGuard() {
            for (cudaEvent_t x : e)
                if (x) cudaEventDestroy(x);
        }
    } event_guard{events};
    for (auto& e : events) FP4_CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    // experts_host: every expert slot's codes address, for the load's expert kernels and the forward pass
    uint8_t* const* ctab = nullptr;
    if (p.r_ctab != Plan::kNone) {
        std::vector<uint8_t*> tab(p.code_at.size());
        for (size_t s = 0; s < tab.size(); ++s) {
            const uint32_t at = p.code_at[s];
            tab[s] = static_cast<uint8_t*>(p.regions[(at & Plan::kHostCodes) ? p.r_hcodes : p.r_codes].ptr) +
                     (at & ~Plan::kHostCodes) * kExpertCodes;
        }
        FP4_CUDA(cudaMemcpyAsync(p.regions[p.r_ctab].ptr, tab.data(), tab.size() * sizeof(void*), cudaMemcpyHostToDevice, stream));
        FP4_CUDA(cudaStreamSynchronize(stream));
        ctab = static_cast<uint8_t* const*>(p.regions[p.r_ctab].ptr);
        st.host_experts = p.host_experts;
    }

    auto* ring_host = static_cast<uint8_t*>(ring->host);
    auto* ring_dev = static_cast<uint8_t*>(ring->dev);
    auto* table_host = static_cast<uint8_t*>(tables->host);
    auto* table_dev = static_cast<uint8_t*>(tables->dev);
    std::vector<uint32_t> buffer_chunk(buffers, 0);
    std::deque<uint32_t> free_buffers, converting;
    for (uint32_t b = 0; b < buffers; ++b) free_buffers.push_back(b);
    size_t next = 0, end = 0;   // the running pass: chunks [next, end) not yet submitted
    uint32_t reading = 0;
    auto reclaim = [&](bool wait_for_one) -> Result<void> {
        while (!converting.empty()) {
            const uint32_t b = converting.front();
            cudaError_t e = cudaEventQuery(events[b]);
            if (e == cudaErrorNotReady && wait_for_one && free_buffers.empty()) e = cudaEventSynchronize(events[b]);
            if (e == cudaErrorNotReady) break;
            FP4_TRY(gpu::check(e, "conversion kernel"));
            converting.pop_front();
            free_buffers.push_back(b);
        }
        return {};
    };
    auto issue = [&]() -> Result<void> {
        while (reading < in_flight && next < end) {
            if (free_buffers.empty()) FP4_TRY(reclaim(reading == 0));
            if (free_buffers.empty()) break;
            const uint32_t b = free_buffers.front();
            free_buffers.pop_front();
            const load::Chunk& c = p.chunks[next];
            buffer_chunk[b] = static_cast<uint32_t>(next++);
            FP4_TRY(queue.value()->submit(c.file, c.offset, c.bytes, ring_host + static_cast<size_t>(b) * block, b));
            ++reading;
        }
        return {};
    };
    std::vector<load::ReadQueue::Done> completions(buffers);
    // One pass: its chunks read and their conversion kernels enqueued (in completion order, on `stream`).
    auto run_pass = [&](const Pass& ps) -> Result<void> {
        const auto io_start = Clock::now();
        next = ps.chunk0, end = ps.chunk1;
        size_t done = ps.chunk0;
        FP4_TRY(issue());
        while (done < ps.chunk1) {
            auto got = queue.value()->wait(completions);
            if (!got) return std::unexpected(got.error());
            for (size_t i = 0; i < *got; ++i) {
                const load::ReadQueue::Done& d = completions[i];
                const uint32_t b = d.tag;
                --reading;
                const load::Chunk& c = p.chunks[buffer_chunk[b]];
                if (d.error || d.bytes < c.need)
                    return fail("read of {} at {} returned {} of {} bytes (error {})", files[c.file].string(), c.offset, d.bytes, c.need, d.error);
                auto* table = reinterpret_cast<load::GpuPiece*>(table_host + static_cast<size_t>(b) * table_bytes);
                for (uint32_t k = 0; k < c.pieces; ++k) {
                    const load::Piece& pc = p.pieces[c.first_piece + k];
                    const uint32_t layout = pc.layout == load::Layout::fp4_codes ? load::kFp4Codes : load::kAsStored;
                    table[k] = load::GpuPiece{reinterpret_cast<uint64_t>(p.regions[pc.region].ptr) + pc.dst_offset, pc.tofs, pc.src,
                                              pc.bytes, layout, pc.cols};
                }
                FP4_CUDA(enqueue_convert16(reinterpret_cast<const load::GpuPiece*>(table_dev + static_cast<size_t>(b) * table_bytes),
                                               c.pieces, ring_dev + static_cast<size_t>(b) * block, stream));
                FP4_CUDA(cudaEventRecord(events[b], stream));
                converting.push_back(b);
                st.read_bytes += c.bytes;
                ++done;
            }
            FP4_TRY(reclaim(false));
            FP4_TRY(issue());
        }
        st.io_s += seconds(io_start, Clock::now());
        return {};
    };
    if (!held) FP4_TRY(run_pass(p.passes[0]));
    FP4_CUDA(cudaStreamSynchronize(stream));

    // The routed experts: MXFP4 -> NVFP4 in place (expert_s2: the same values, the scales to the 2-bit form).
    const auto te = Clock::now();
    auto* cnt = static_cast<unsigned long long*>(counters->host);
    std::vector<k::VqLayer> vq_layers;   // Flash: per expert layer
    if constexpr (profile::kFlash) {
        if (p.vq.layers() && !p.hold_fill) {
            auto l = vq::load(p.vq, static_cast<uint8_t*>(p.regions[p.r_vq].ptr), static_cast<const uint8_t**>(p.regions[p.r_vqt].ptr), stream, p.held_experts != nullptr);
            if (!l) return std::unexpected(l.error());
            vq_layers = std::move(l->layers);
            st.vq_s = l->seconds;
            st.vq_read = l->read_bytes;
        }
    } else if (p.expert_layers() && !p.expert_s2)   // expert_s2: in the staged passes below
        FP4_CUDA(experts_to_nvfp4(static_cast<uint8_t*>(p.regions[p.r_codes].ptr), static_cast<uint8_t*>(p.regions[p.r_scales].ptr),
                                  static_cast<float*>(p.regions[p.r_scale2].ptr), p.expert_layers() * kExperts * 2,
                                  static_cast<unsigned long long*>(counters->dev), stream));
    FP4_CUDA(cudaStreamSynchronize(stream));
    st.experts_s = seconds(te, Clock::now());
    // w2 unit-major (moe_sparse): the codes must be in fragment order while expert_s2 re-rounds them, so then after
    // the staged passes
    auto to_units = [&]() -> Result<void> {
        // w2 unit-major, in batches through a scratch of 64 matrices (108 MB, freed at once); expert_s2: the codes only
        const auto tu = Clock::now();
        constexpr int kBatch = 64;
        void* scratch = nullptr;
        FP4_CUDA(cudaMalloc(&scratch, static_cast<size_t>(kBatch) * (kExpertMatCodes + kExpertMatScales)));
        const cudaError_t eu = k::experts_w2_to_units(static_cast<uint8_t*>(p.regions[p.r_codes].ptr),
                                                      p.expert_s2 ? nullptr : static_cast<uint8_t*>(p.regions[p.r_scales].ptr),
                                                      p.expert_layers() * kExperts, static_cast<uint8_t*>(scratch), kBatch, stream, ctab);
        const cudaError_t es = cudaStreamSynchronize(stream);
        cudaFree(scratch);
        FP4_CUDA(eu);
        FP4_CUDA(es);
        // the dead-unit mask from the codes in their final form (re-rounded blocks included)
        const uint64_t words = static_cast<uint64_t>(p.expert_layers()) * kExperts * kExpertAliveWords;
        auto* alive = static_cast<uint32_t*>(p.regions[p.r_alive].ptr);
        FP4_CUDA(k::experts_alive_mask(static_cast<const uint8_t*>(p.regions[p.r_codes].ptr), p.expert_layers() * kExperts, alive, stream, ctab));
        std::vector<uint32_t> host(words);
        FP4_CUDA(cudaMemcpyAsync(host.data(), alive, words * 4, cudaMemcpyDeviceToHost, stream));
        FP4_CUDA(cudaStreamSynchronize(stream));
        st.dead_units.assign(static_cast<size_t>(p.expert_layers()), 0);
        for (uint64_t i = 0; i < words; ++i)
            st.dead_units[i / (kExperts * kExpertAliveWords)] += 32 - static_cast<uint32_t>(std::popcount(host[i]));
        st.units_s = seconds(tu, Clock::now());
        return {};
    };
    if (p.moe_sparse && p.expert_layers() && !p.expert_s2) FP4_TRY(to_units());

    // The staged passes: a pass's BF16 rows, then its matrices quantized from them, all in stream order (the next pass's
    // conversions overwrite the staging buffer only after these kernels). K8: row scale amax / 127, codes rounded to
    // nearest even (kern::prod8_quantize); NVFP4: convert.h nvfp4_quantize under the matrix's amax.
    std::vector<float> q4_scale2(static_cast<size_t>(p.n_q4), 1.f);
    if (held) {
        if (p.n_q4) FP4_CUDA(cudaMemcpy(q4_scale2.data(), static_cast<float*>(p.regions[p.r_q4s].ptr) + p.n_q4, q4_scale2.size() * 4, cudaMemcpyDeviceToHost));
    } else if (p.passes.size() > 1) {
        const auto tq = Clock::now();
        auto* q4s = p.n_q4 ? static_cast<unsigned*>(p.regions[p.r_q4s].ptr) : nullptr;   // [n_q4] amax bits, [n_q4] f32 scale2
        if (q4s) FP4_CUDA(cudaMemsetAsync(q4s, 0, static_cast<size_t>(p.n_q4) * 8, stream));
        for (size_t k = 1; k < p.passes.size(); ++k) {
            const Pass& ps = p.passes[k];
            FP4_TRY(run_pass(ps));
            if (ps.x1 > ps.x0) {   // expert_s2: these experts' E8M0 scales are staged
                auto* cdev = static_cast<unsigned long long*>(counters->dev);
                FP4_CUDA(experts_to_s2(ctab ? nullptr : static_cast<uint8_t*>(p.regions[p.r_codes].ptr) + static_cast<uint64_t>(ps.x0) * kExpertCodes,
                                       static_cast<const uint8_t*>(stage.ptr),
                                       static_cast<uint8_t*>(p.regions[p.r_scales].ptr) + static_cast<uint64_t>(ps.x0) * kExpertS2,
                                       static_cast<float*>(p.regions[p.r_scale2].ptr) + static_cast<uint64_t>(ps.x0) * 2,
                                       static_cast<uint8_t*>(p.regions[p.r_esc].ptr), reinterpret_cast<unsigned*>(cdev + 8),
                                       static_cast<int>(ps.x1 - ps.x0), cdev, stream, ctab ? ctab + ps.x0 : nullptr));
            }
            for (uint32_t ji = ps.job0; ji < ps.job1; ++ji) {
                const QJob& j = p.qjobs[ji];
                const QMat& q = p.qmats[static_cast<size_t>(j.mat)];
                const auto* src = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(stage.ptr) + j.stage);
                uint8_t* base = static_cast<uint8_t*>(p.regions[qregion(p, q)].ptr) + q.offset;
                const uint64_t MK = static_cast<uint64_t>(q.M) * q.K;
                if (q.fmt == QFmt::k8) {
                    FP4_CUDA(kern::prod8_quantize(src, j.rows, q.K, base + static_cast<uint64_t>(j.row0) * q.K,
                                                  reinterpret_cast<float*>(base + MK) + j.row0, stream));
                } else {
                    FP4_CUDA(nvfp4_amax(src, MK, q4s + q.index, stream));
                    FP4_CUDA(nvfp4_quantize(src, q.M, q.K, q4s + q.index, base, base + MK / 2, reinterpret_cast<float*>(q4s + p.n_q4) + q.index,
                                            p.t4_search, stream));
                }
            }
        }
        FP4_CUDA(cudaStreamSynchronize(stream));
        if (q4s) FP4_CUDA(cudaMemcpy(q4_scale2.data(), q4s + p.n_q4, q4_scale2.size() * 4, cudaMemcpyDeviceToHost));
        FP4_CUDA(cudaFree(stage.ptr));
        stage.ptr = nullptr;
        p.regions[p.r_stage].ptr = nullptr;
        st.stage_s = seconds(tq, Clock::now());
        st.stage_passes = static_cast<int>(p.passes.size()) - 1;
    }
    if (p.expert_s2 && p.expert_layers()) {
        st.s2_escapes = *reinterpret_cast<const unsigned*>(cnt + 8);
        if (cnt[2]) return fail("expert_s2: {} w1 rows span more than 4 scale steps (no escape form for w1)", cnt[2]);
        if (cnt[3]) return fail("expert_s2: {} escape entries, more than the table's {}", st.s2_escapes, kS2EscMax);
        FP4_TRY(to_units());
    }
    st.inexact_blocks = cnt[0];
    st.changed_codes = cnt[1];
    st.expert_blocks = static_cast<uint64_t>(p.expert_layers()) * kExperts * 2 * kExpertMatScales;
    // The trunk4 side file's matrices: codes and scales as stored (row-major, a fused matrix's tensors one below the
    // other), into kern/prod's fragment order on the host, then to their region; scale2 from the file.
    if (p.n_t4_file && !held) {
        const auto tf = Clock::now();
#ifdef _MSC_VER
        std::FILE* f = _wfopen(p.t4_file.c_str(), L"rb");
#else
        std::FILE* f = std::fopen(p.t4_file.c_str(), "rb");
#endif
        if (!f) return fail("cannot open the trunk4 file {}", p.t4_file.string());
        struct Closer {
            std::FILE* f;
            ~Closer() {
#ifndef _WIN32
                // Read once, here, through the page cache: out of it with the file (1.9 GB that on a DGX Spark the
                // GPU's own allocations would first have to win back), as the Qwen engine does with its side file
                ::posix_fadvise(::fileno(f), 0, 0, POSIX_FADV_DONTNEED);
#endif
                std::fclose(f);
            }
        } closer{f};
        auto read_at = [&](uint64_t at, void* dst, size_t bytes) {
#ifdef _MSC_VER
            return _fseeki64(f, static_cast<long long>(at), SEEK_SET) == 0 && std::fread(dst, 1, bytes, f) == bytes;
#else   // glibc: fseeko with its 64-bit off_t
            return fseeko(f, static_cast<off_t>(at), SEEK_SET) == 0 && std::fread(dst, 1, bytes, f) == bytes;
#endif
        };
        std::vector<uint8_t> codes, scales, cf, sf;
        for (size_t k = 0; k < p.t4_parts.size();) {
            const int mi = p.t4_parts[k].mat;
            const QMat& q = p.qmats[static_cast<size_t>(mi)];
            const size_t rb = static_cast<size_t>(q.K) / 2, sb = static_cast<size_t>(q.K) / 16;
            codes.resize(static_cast<size_t>(q.M) * rb), scales.resize(static_cast<size_t>(q.M) * sb);
            int row = 0;
            float s2 = 0.f;
            for (bool first = true; k < p.t4_parts.size() && p.t4_parts[k].mat == mi; ++k, first = false) {
                const T4Part& t = p.t4_parts[k];
                float v = 0.f;
                if (row + t.rows > q.M || !read_at(t.codes, codes.data() + static_cast<size_t>(row) * rb, static_cast<size_t>(t.rows) * rb) ||
                    !read_at(t.scales, scales.data() + static_cast<size_t>(row) * sb, static_cast<size_t>(t.rows) * sb) || !read_at(t.scale2, &v, 4))
                    return fail("{}: cannot read the values of {}", p.t4_file.string(), q.first);
                if (!(v > 0.f && v < 1e30f) || (!first && std::memcmp(&v, &s2, 4) != 0))
                    return fail("{}: scale2 of {} is {} (a fused matrix's tensors share one, > 0)", p.t4_file.string(), q.first, v);
                s2 = v;
                row += t.rows;
            }
            if (row != q.M) return fail("{}: {} rows of {}, expected {}", p.t4_file.string(), row, q.first, q.M);
            cf.resize(codes.size()), sf.resize(scales.size());
            kern::prod_nvfp4_layout(codes.data(), scales.data(), q.M, q.K, cf.data(), sf.data());
            uint8_t* base = static_cast<uint8_t*>(p.regions[p.r_q4].ptr) + q.offset;
            // On the load's stream, then waited for (cf and sf are refilled for the next matrix): a plain cudaMemcpy
            // runs on the legacy stream, which the engine's non-blocking streams do not wait for, and from pageable
            // memory it may return before its DMA has landed (src/nano README "Start-up writes behind the engine's back")
            FP4_CUDA(cudaMemcpyAsync(base, cf.data(), cf.size(), cudaMemcpyHostToDevice, stream));
            FP4_CUDA(cudaMemcpyAsync(base + cf.size(), sf.data(), sf.size(), cudaMemcpyHostToDevice, stream));
            FP4_CUDA(cudaStreamSynchronize(stream));
            q4_scale2[static_cast<size_t>(q.index)] = s2;
            st.t4_file_bytes += codes.size() + scales.size();
            ++st.t4_file_mats;
        }
        st.t4_file_s = seconds(tf, Clock::now());
    }
    // NIBBLER_NANO_MTP_WEIGHTS=<file>: other values for the draft head's tensors, over the loaded ones (tools/flash/mtp_export.py). It
    // drafts only: what is kept is the trunk's choice, so the answers' distribution does not depend on this file. Held weights
    // (hold.h) are written where they lie: the holder and whoever attaches after this have the new head too, until a start
    // with the release's values. File: "NMTP1\0\0\0", u32 count, then per tensor u32 name length, name, u32 rows, u32 cols
    // (a vector: 1 row), BF16 values row-major.
    if (const char* path = std::getenv("NIBBLER_NANO_MTP_WEIGHTS"); path && *path && p.mtp && !p.hold_fill) {
        std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(std::fopen(path, "rb"), &std::fclose);
        char magic[8];
        uint32_t count = 0;
        if (!f || std::fread(magic, 1, 8, f.get()) != 8 || std::memcmp(magic, "NMTP1\0\0", 8) != 0 || std::fread(&count, 4, 1, f.get()) != 1 || count > 256)
            return fail("{}: not a file of draft head weights", path);
        struct Item {
            std::string name;
            uint32_t rows = 0, cols = 0;
            std::vector<uint16_t> v;
            bool used = false;
        };
        std::vector<Item> items(count);
        for (Item& t : items) {   // all of it before the first write
            uint32_t len = 0, dims[2];
            if (std::fread(&len, 4, 1, f.get()) != 1 || len > 256) return fail("{}: broken", path);
            t.name.resize(len);
            if (std::fread(t.name.data(), 1, len, f.get()) != len || std::fread(dims, 4, 2, f.get()) != 2) return fail("{}: broken", path);
            t.rows = dims[0], t.cols = dims[1];
            const model::TensorInfo* ti = p.index.find(t.name);
            if (!t.name.starts_with("mtp_") || !ti || ti->dtype != model::DType::bf16 || ti->bytes != uint64_t{2} * t.rows * t.cols)
                return fail("{}: {} [{}, {}] is not a BF16 tensor of the draft head", path, t.name, t.rows, t.cols);
            t.v.resize(static_cast<size_t>(t.rows) * t.cols);
            if (std::fread(t.v.data(), 2, t.v.size(), f.get()) != t.v.size()) return fail("{}: ends inside {}", path, t.name);
        }
        for (Item& t : items)
            if (const void* at = w->ptr(t.name)) {   // stored as BF16
                FP4_CUDA(cudaMemcpyAsync(const_cast<void*>(at), t.v.data(), t.v.size() * 2, cudaMemcpyHostToDevice, stream));
                FP4_CUDA(cudaStreamSynchronize(stream));
                t.used = true;
            }
        for (const QMat& q : p.qmats) {
            if (!q.first.starts_with("mtp_")) continue;
            std::vector<uint16_t> rows;   // the matrix as it was quantized: a fused one is wq, wk, wv one below the other
            std::vector<std::string> parts{q.first};
            if (const size_t k = q.first.find("attention.wq."); k != std::string::npos && q.M == kDsaIn)
                for (const char* n : {"wk", "wv"}) parts.push_back(std::string(q.first).replace(k + 10, 2, n));
            size_t found = 0;
            for (const std::string& n : parts)
                for (Item& t : items)
                    if (t.name == n && t.cols == static_cast<uint32_t>(q.K)) rows.insert(rows.end(), t.v.begin(), t.v.end()), t.used = true, ++found;
            if (!found) continue;
            const uint64_t MK = static_cast<uint64_t>(q.M) * q.K;
            if (found != parts.size() || rows.size() != MK) return fail("{}: {} needs all of its {} tensors", path, q.first, parts.size());
            void* src = nullptr;
            FP4_CUDA(cudaMalloc(&src, MK * 2));
            std::unique_ptr<void, cudaError_t (*)(void*)> hold_src(src, &cudaFree);
            FP4_CUDA(cudaMemcpyAsync(src, rows.data(), MK * 2, cudaMemcpyHostToDevice, stream));
            uint8_t* base = static_cast<uint8_t*>(p.regions[qregion(p, q)].ptr) + q.offset;
            if (q.fmt == QFmt::k8) {
                FP4_CUDA(kern::prod8_quantize(static_cast<const uint16_t*>(src), q.M, q.K, base, reinterpret_cast<float*>(base + MK), stream));
            } else {
                auto* q4s = static_cast<unsigned*>(p.regions[p.r_q4s].ptr);
                FP4_CUDA(cudaMemsetAsync(q4s + q.index, 0, 4, stream));   // nvfp4_amax keeps the larger one
                FP4_CUDA(nvfp4_amax(static_cast<const uint16_t*>(src), MK, q4s + q.index, stream));
                FP4_CUDA(nvfp4_quantize(static_cast<const uint16_t*>(src), q.M, q.K, q4s + q.index, base, base + MK / 2,
                                        reinterpret_cast<float*>(q4s + p.n_q4) + q.index, p.t4_search, stream));
                FP4_CUDA(cudaMemcpyAsync(&q4_scale2[static_cast<size_t>(q.index)], q4s + p.n_q4 + q.index, 4, cudaMemcpyDeviceToHost, stream));
            }
            FP4_CUDA(cudaStreamSynchronize(stream));
        }
        for (const Item& t : items)
            if (!t.used) return fail("{}: {} has no place in this plan", path, t.name);
        std::fprintf(stderr, "nano: draft head from %s (%u tensors)\n", path, count);
    }
    if (p.hold_fill) {   // the holder: the scales where the users read them; no experts, so no model to refer to
        if (p.n_q4) FP4_CUDA(cudaMemcpy(static_cast<float*>(p.regions[p.r_q4s].ptr) + p.n_q4, q4_scale2.data(), q4_scale2.size() * 4, cudaMemcpyHostToDevice));
        st.total_s = seconds(t0, Clock::now());
        return w;
    }

    // References.
    Weights& W = *w;
    W.config = p.config;
    const Config& c = W.config;
    auto dev = [&](const std::string& name) -> Result<const uint16_t*> {
        const void* q = W.ptr(name);
        if (!q) return fail("tensor {} not loaded", name);
        return static_cast<const uint16_t*>(q);
    };
    // A linear: K8 or NVFP4 when it was quantized (its first tensor names it), else BF16 as stored. fused: the first
    // tensor of a group placed back to back (M rows in all).
    auto bf16_mat = [&](const std::string& name, int M, int K, bool fused = false) -> Result<Linear> {
        const model::TensorInfo* t = p.index.find(name);
        if (!t || (fused ? t->dtype != model::DType::bf16 : !is_shape(*t, model::DType::bf16, {M, K})))
            return fail("tensor {} missing or not BF16 {}x{}", name, M, K);
        Linear l;
        for (const QMat& q : p.qmats)
            if (q.first == name) {
                if (q.M != M || q.K != K) return fail("quantized matrix {} is {}x{}, expected {}x{}", name, q.M, q.K, M, K);
                const uint8_t* base = static_cast<const uint8_t*>(p.regions[qregion(p, q)].ptr) + q.offset;
                const size_t MK = static_cast<size_t>(q.M) * K;
                if (q.fmt == QFmt::k8) {
                    l.k8 = kern::K8Matrix{M, K, kern::prod8_chains(M, K), base, reinterpret_cast<const float*>(base + MK)};
                    return l;
                }
                l.bf = kern::ProdMatrix{kern::WFmt::nvfp4, q.M, K, kern::prod_chains(kern::WFmt::nvfp4, q.M, K), base, base + MK / 2,
                                        q4_scale2[static_cast<size_t>(q.index)]};
                l.h16 = static_cast<uint16_t*>(p.regions[p.r_h16].ptr);
                l.h16_elems = p.regions[p.r_h16].bytes / 2;
                return l;
            }
        auto q = dev(name);
        if (!q) return std::unexpected(q.error());
        int chains = kern::prod_chains(kern::WFmt::bf16, M, K);
        if (p.kplan_alt) chains = chains > 1 ? chains / 2 : (K / 64) % 2 == 0 && K / 128 >= 2 ? 2 : 1;   // the noise floor's other order
        l.bf = kern::ProdMatrix{kern::WFmt::bf16, M, K, chains, *q, nullptr, 1.f};
        // ref_mx8: a linear the release serves as MXFP8 (its first tensor has a qscale_weight; the fused DSA input's three
        // all have one) gets its E4M3 values in place, by the qscales' own rule (the scale computed, not read)
        if (p.ref_mx8 && name.ends_with(".weight") && p.index.find(name.substr(0, name.size() - 6) + "qscale_weight")) {
            FP4_CUDA(kern::mx8_fake_weights(const_cast<uint16_t*>(*q), M, K, stream));
            FP4_CUDA(cudaStreamSynchronize(stream));   // before any engine stream reads them (README "Start-up writes")
            l.mx8 = true;
            l.h16 = static_cast<uint16_t*>(p.regions[p.r_h16].ptr);
            l.h16_elems = p.regions[p.r_h16].bytes / 2;
        }
        return l;
    };
    auto host3 = [&](const std::string& name, float out[3]) -> Result<void> {
        auto q = dev(name);
        if (!q) return std::unexpected(q.error());
        uint16_t v[3];
        FP4_CUDA(cudaMemcpy(v, *q, 6, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 3; ++i) out[i] = bf16_value(v[i]);
        return {};
    };
    auto read_w = [&](const std::string& logit, const std::string& norm, ReadW& r) -> Result<void> {
        float l[3];
        FP4_TRY(host3(logit, l));
        for (int i = 0; i < 3; ++i) r.a[i] = bf16_value(bf16_bits(sigmoid(l[i])));   // rounded to BF16 before use (01 4.2)
        auto q = dev(norm);
        if (!q) return std::unexpected(q.error());
        r.norm = *q;
        return {};
    };
    auto write_w = [&](const std::string& pre, WriteW& wr) -> Result<void> {
        float wl[3], rt[3];
        FP4_TRY(host3(pre + ".write_logit", wl));
        FP4_TRY(host3(pre + ".discount.retention_logit", rt));
        for (int i = 0; i < 3; ++i) {
            wr.g[i] = 2.0f * sigmoid(wl[i]);
            wr.k[i] = 1.0f - static_cast<float>(c.max_forget) * sigmoid(-rt[i]);
        }
        return {};
    };
    auto set = [](auto& out, auto r) -> Result<void> {
        if (!r) return std::unexpected(r.error());
        out = *r;
        return {};
    };

    std::vector<float> scale2_all(profile::kFlash ? 0 : static_cast<size_t>(p.expert_layers()) * kExperts * 2);
    if (!scale2_all.empty())
        FP4_CUDA(cudaMemcpy(scale2_all.data(), p.regions[p.r_scale2].ptr, scale2_all.size() * 4, cudaMemcpyDeviceToHost));
    // The lightning indexer of an attention whose tensors start with `A` ("...attention.").
    auto indexer_w = [&](const std::string& A, DsaW& d) -> Result<void> {
        FP4_TRY(set(d.idx_in, bf16_mat(A + "indexer.wk.weight", kIdxDim + kIdxHeads, kDim, true)));
        FP4_TRY(set(d.idx_q, bf16_mat(A + "indexer.wq_b.weight", kIdxHeads * kIdxDim, kDim)));
        FP4_TRY(set(d.idx_qn_w, dev(A + "indexer.q_input_norm.weight")));
        FP4_TRY(set(d.idx_qn_b, dev(A + "indexer.q_input_norm.bias")));
        FP4_TRY(set(d.idx_kn_w, dev(A + "indexer.k_norm.weight")));
        FP4_TRY(set(d.idx_kn_b, dev(A + "indexer.k_norm.bias")));
        return {};
    };
    // A latent MoE whose tensors start with `F` and whose experts are expert layer `el` of the expert regions.
    auto moe_w = [&](const std::string& F, int el, MoeW& m) -> Result<void> {
        FP4_TRY(set(m.gate, bf16_mat(F + "gate.weight", kExperts, kDim)));
        const void* bias = W.ptr(F + "router_biases");
        if (!bias) return fail("tensor {}router_biases not loaded", F);
        m.bias = static_cast<const float*>(bias);
        FP4_TRY(set(m.down, bf16_mat(F + "routed_expert_down_proj.weight", kLatent, kDim)));
        FP4_TRY(set(m.up, bf16_mat(F + "routed_expert_up_proj.weight", kDim, kLatent)));
        FP4_TRY(set(m.lnorm, dev(F + "routed_expert_norm.weight")));
        FP4_TRY(set(m.sh_w1, bf16_mat(F + "shared_experts.w1.weight", kExpertHidden, kDim)));
        FP4_TRY(set(m.sh_w2, bf16_mat(F + "shared_experts.w2.weight", kDim, kExpertHidden)));
        if constexpr (profile::kFlash) {
            if (el < 0 || el >= static_cast<int>(vq_layers.size())) return fail("hVQ expert layer {} not loaded", el);
            m.vq = vq_layers[static_cast<size_t>(el)];
            return {};
        }
        const uint64_t first = static_cast<uint64_t>(el) * kExperts;
        m.codes = ctab ? nullptr : static_cast<uint8_t*>(p.regions[p.r_codes].ptr) + first * kExpertCodes;
        if (ctab) m.ctab = ctab + first;
        m.scales = static_cast<uint8_t*>(p.regions[p.r_scales].ptr) + first * kExpertScales;
        m.scale2 = static_cast<float*>(p.regions[p.r_scale2].ptr) + first * 2;
        m.scale2_host.assign(scale2_all.begin() + static_cast<ptrdiff_t>(first * 2),
                             scale2_all.begin() + static_cast<ptrdiff_t>((first + kExperts) * 2));
        if (p.expert_s2) {
            m.s2 = true;
            m.scales = static_cast<uint8_t*>(p.regions[p.r_scales].ptr) + first * kExpertS2;
            m.esc = static_cast<const uint8_t*>(p.regions[p.r_esc].ptr);
        }
        if (p.r_alive != Plan::kNone) m.alive = static_cast<const uint32_t*>(p.regions[p.r_alive].ptr) + first * kExpertAliveWords;
        // K-plans: chosen once per shape (prod.h); 10 experts per call in decode.
        m.w1_chains = kern::prod_chains(kern::WFmt::nvfp4, kExpertHidden, kLatent, kExpertsPerToken);
        m.w2_chains = kern::prod_chains(kern::WFmt::nvfp4, kLatent, kExpertHidden, kExpertsPerToken);
        return {};
    };

    W.gdp.resize(static_cast<size_t>(c.n_gdp));
    W.dsa.resize(static_cast<size_t>(c.n_dsa));
    W.moe.resize(static_cast<size_t>(c.n_moe));
    W.dense.resize(static_cast<size_t>(c.n_dense));
    W.blocks.resize(c.blocks.size());
    for (size_t bi = static_cast<size_t>(p.first_block); bi < static_cast<size_t>(p.end_block); ++bi) {
        const Block& b = c.blocks[bi];
        BlockW& bw = W.blocks[bi];
        const std::string L = std::format("layers.{}.", b.mixer);
        FP4_TRY(read_w(L + "attention_connection.reader.read_logit", L + "attention_norm.weight", bw.mix_read));
        FP4_TRY(write_w(L + "attention_connection.writer", bw.mix_write));
        const std::string A = L + "attention.";
        if (b.kind == Mixer::gdp) {
            GdpW& g = W.gdp[static_cast<size_t>(b.gdp)];
            FP4_TRY(set(g.in, bf16_mat(A + "wq.weight", kGdpIn, kDim, true)));
            FP4_TRY(set(g.wo, bf16_mat(A + "wo.weight", kDim, kGdpGate)));
            FP4_TRY(set(g.q_conv, dev(A + "q_conv1d.weight")));
            FP4_TRY(set(g.k_conv, dev(A + "k_conv1d.weight")));
            FP4_TRY(set(g.v_conv, dev(A + "v_conv1d.weight")));
            FP4_TRY(set(g.a_log, dev(A + "decay.A_log")));
            FP4_TRY(set(g.dt_bias, dev(A + "decay.dt_bias")));
            FP4_TRY(set(g.o_norm, dev(A + "o_norm.weight")));
        } else {
            DsaW& d = W.dsa[static_cast<size_t>(b.dsa)];
            FP4_TRY(set(d.in, bf16_mat(A + "wq.weight", kDsaIn, kDim, true)));
            FP4_TRY(set(d.wo, bf16_mat(A + "wo.weight", kDim, kHeads * kHeadDim)));
            FP4_TRY(indexer_w(A, d));
        }
        if (b.ffn == Ffn::none) continue;
        const std::string F = std::format("layers.{}.", b.ffn_tensors);
        FP4_TRY(read_w(F + "ffn_connection.reader.read_logit", F + "ffn_norm.weight", bw.ffn_read));
        FP4_TRY(write_w(F + "ffn_connection.writer", bw.ffn_write));
        if (b.ffn == Ffn::dense) {
            DenseW& d = W.dense[static_cast<size_t>(b.dense)];
            FP4_TRY(set(d.w1, bf16_mat(F + "ffn.ffn.w1.weight", kDenseHidden, kDim)));
            FP4_TRY(set(d.w2, bf16_mat(F + "ffn.ffn.w2.weight", kDim, kDenseHidden)));
        } else {
            FP4_TRY(read_w(F + "shortcut_moe_reader.read_logit", F + "shortcut_moe_pre_norm.weight", bw.short_read));
            FP4_TRY(moe_w(F, b.moe - p.moe_first, W.moe[static_cast<size_t>(b.moe)]));
        }
    }
    if (p.mtp) {
        MtpW& m = W.mtp;
        const std::string M = "mtp_layers.0.";
        FP4_TRY(set(m.norm_e, dev("mtp_norm_e.weight")));
        FP4_TRY(set(m.norm_h, dev("mtp_norm_h.weight")));
        FP4_TRY(set(m.proj, bf16_mat("mtp_linear.weight", kDim, 2 * kDim)));
        FP4_TRY(set(m.attn_norm, dev(M + "attention_norm.weight")));
        if constexpr (profile::kMtpShortcut) FP4_TRY(set(m.short_norm, dev(M + "shortcut_moe_pre_norm.weight")));
        FP4_TRY(set(m.ffn_norm, dev(M + "ffn_norm.weight")));
        FP4_TRY(set(m.out_norm, dev("mtp_norm.weight")));
        FP4_TRY(set(m.attn.in, bf16_mat(M + "attention.wq.weight", kDsaIn, kDim, true)));
        FP4_TRY(set(m.attn.wo, bf16_mat(M + "attention.wo.weight", kDim, kHeads * kHeadDim)));
        FP4_TRY(indexer_w(M + "attention.", m.attn));
        FP4_TRY(moe_w(M, p.moe_layers, m.moe));
    }
    W.embed = p.first_block == 0 ? static_cast<const uint16_t*>(p.regions[p.r_embed].ptr) : nullptr;
    if (W.has_head()) {
        FP4_TRY(set(W.head, bf16_mat("output.weight", kVocab, kDim)));
        if (p.r_hs != Plan::kNone && p.basis.d > 0) {
            FP4_CUDA(head_reduced_build(W.head.k8, p.basis, p.regions[p.r_hs].ptr, W.screen, stream));
        } else if (p.r_hs != Plan::kNone) {
            FP4_CUDA(head_screen_build(W.head.k8, p.regions[p.r_hs].ptr, W.screen, stream));
        }
        FP4_TRY(read_w("wide_residual_readout.read_logit", "norm.weight", W.final_read));
    }
    st.total_s = seconds(t0, Clock::now());
    return w;
}

}  // namespace fp4::nano
