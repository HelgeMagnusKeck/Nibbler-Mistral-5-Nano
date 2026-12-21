// plan.cpp - where every tensor goes (design A9) and how the files are read: regions, read blocks, pieces.
// Placement rules, in order:
//   model.visual.*, mtp.*                         skipped (design 16: no vision, no MTP)
//   embed_tokens                                  mapped host (one row per token)
//   ngram_embedding.shard_k                       mapped host, joined in numeric shard order (S05 4.6 T1)
//   layers.L.mlp.experts.E.{gate,up,down}_proj.*  device: codes and scales in fragment order, scalars gathered
//   drafter candidate_selector.*_codebook         mapped host
//   everything else                               device, as stored, 256-byte aligned
// LoadOptions::tables_device puts the three "mapped host" kinds in device regions of their own instead (after the
// others, so the rest of the block keeps its offsets).
#include <algorithm>
#include <charconv>
#include <format>

#include "src/load/loader.h"

namespace fp4::load {

namespace {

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

// "model.language_model.layers.L.mlp.experts.E.<proj>.<kind>" -> L, E, proj (0 gate, 1 up, 2 down), kind
// (0 weight, 1 weight_scale, 2 weight_scale_2, 3 input_scale).
bool parse_expert(std::string_view s, int& layer, int& expert, int& proj, int& kind) {
    if (!eat(s, "model.language_model.layers.") || !eat_int(s, layer) || !eat(s, ".mlp.experts.") || !eat_int(s, expert) ||
        !eat(s, "."))
        return false;
    if (eat(s, "gate_proj.")) proj = 0;
    else if (eat(s, "up_proj.")) proj = 1;
    else if (eat(s, "down_proj.")) proj = 2;
    else return false;
    if (s == "weight") kind = 0;
    else if (s == "weight_scale") kind = 1;
    else if (s == "weight_scale_2") kind = 2;
    else if (s == "input_scale") kind = 3;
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

uint32_t add_region(LoadPlan& p, std::string tag, Where where, uint64_t bytes) {
    p.regions.push_back(Region{std::move(tag), where, bytes, nullptr, nullptr, false});
    return static_cast<uint32_t>(p.regions.size() - 1);
}

}  // namespace

uint64_t LoadPlan::device_bytes() const {
    uint64_t sum = 0;
    for (const Region& r : regions)
        if (r.where == Where::device) sum = align_up(sum, kAlign) + r.bytes;
    return align_up(sum, kAlign);
}

uint64_t LoadPlan::mapped_bytes() const {
    uint64_t sum = 0;
    for (const Region& r : regions)
        if (r.where == Where::mapped) sum += r.bytes;
    return sum;
}

uint64_t LoadPlan::table_bytes() const {
    uint64_t sum = 0;
    for (const Region& r : regions)
        if (r.table) sum += r.bytes;
    return sum;
}

uint64_t LoadPlan::read_bytes() const {
    uint64_t sum = 0;
    for (const Chunk& c : chunks) sum += c.bytes;
    return sum;
}

Result<LoadPlan> make_plan(const LoadOptions& options) {
    LoadPlan p;
    p.options = options;
    if (options.slots < 1 || options.block_bytes < 65536 || options.block_bytes % 4096)
        return fail("bad load options ({} slots, {} byte blocks)", options.slots, options.block_bytes);
    {
        auto c = model::load_text_config(options.main_dir / "config.json");
        if (!c) return std::unexpected(c.error());
        p.config = std::move(*c);
        auto idx = model::TensorIndex::open(options.main_dir);
        if (!idx) return std::unexpected(idx.error());
        p.main = std::move(*idx);
    }
    const bool with_drafter = !options.drafter_dir.empty();
    if (with_drafter) {
        auto c = model::load_drafter_config(options.drafter_dir / "config.json");
        if (!c) return std::unexpected(c.error());
        p.drafter_config = std::move(*c);
        auto idx = model::TensorIndex::open(options.drafter_dir);
        if (!idx) return std::unexpected(idx.error());
        p.drafter = std::move(*idx);
    }

    const model::TextConfig& c = p.config;
    const int64_t H = c.hidden, I = c.moe_intermediate, E = c.experts, L = c.layers;
    if (H % 256 || I % 256 || H <= 0 || I <= 0 || E <= 0 || L <= 0)
        return fail("config: hidden {} and moe_intermediate {} must be multiples of 256", H, I);
    const uint64_t code_bytes = static_cast<uint64_t>(3 * I * H / 2);     // gate + up + down codes of one expert
    const uint64_t scale_bytes = static_cast<uint64_t>(3 * I * H / 16);

    const uint32_t dense = add_region(p, "weights: dense (BF16 as stored)", Where::device, 0);
    p.expert_codes = add_region(p, "weights: expert codes (fragment order)", Where::device, L * E * code_bytes);
    p.expert_scales = add_region(p, "weights: expert scales (K3 order)", Where::device, L * E * scale_bytes);
    p.expert_scale2 = add_region(p, "weights: expert weight_scale_2", Where::device, L * E * 3 * 4);
    p.expert_input_scale = add_region(p, "weights: expert input_scale", Where::device, L * E * 3 * 4);
    const uint32_t drafter = with_drafter ? add_region(p, "drafter: weights (BF16 as stored)", Where::device, 0) : 0;
    const Where tw = options.tables_device ? Where::device : Where::mapped;   // the gather tables' place
    const std::string tt = options.tables_device ? "tables: " : "host: ";
    p.embedding_region = add_region(p, tt + "embedding", tw, 0);
    p.ngram_region = add_region(p, tt + "n-gram table", tw, 0);
    p.regions[p.embedding_region].table = p.regions[p.ngram_region].table = true;

    // ---- main tensors
    std::vector<uint8_t> filled(static_cast<size_t>(L * E * 12), 0);
    int64_t shard_bytes = -1;
    int shards = 0;
    p.main_placed.resize(p.main.tensors().size());
    for (size_t i = 0; i < p.main.tensors().size(); ++i) {
        const model::TensorInfo& t = p.main.tensors()[i];
        Placed& pl = p.main_placed[i];
        if (t.offset % 4 || t.bytes % 4) return fail("tensor {} is not 4-byte aligned in its file", t.name);
        const std::string_view n = t.name;
        if (n.starts_with("model.visual.") || n.starts_with("mtp.")) continue;
        int layer, expert, proj, kind;
        if (n == "model.language_model.embed_tokens.weight") {
            if (!is_shape(t, model::DType::bf16, {c.vocab, H})) return fail("{} is {} {}", n, model::dtype_name(t.dtype), t.shape_text());
            pl = {p.embedding_region, 0, tw, Layout::as_stored, 0};
            p.regions[p.embedding_region].bytes = t.bytes;
        } else if (std::string_view s = n; eat(s, std::format("model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.shard_", c.ple_layer)) &&
                                           s.ends_with(".weight")) {
            int k = -1;
            if (!eat_int(s, k) || s != ".weight" || k < 0 || k >= c.split_ngram_parts) return fail("unexpected n-gram tensor {}", n);
            if (t.dtype != model::DType::f8_e4m3 || t.ndim != 2) return fail("{} is {} {}", n, model::dtype_name(t.dtype), t.shape_text());
            if (shard_bytes < 0) shard_bytes = static_cast<int64_t>(t.bytes);
            if (static_cast<int64_t>(t.bytes) != shard_bytes) return fail("n-gram shards differ in size ({})", n);
            // --ngram-ssd: the table stays in the files (src/engine/ngram_ssd.h reads its rows); nothing is placed
            if (!options.skip_ngram) pl = {p.ngram_region, static_cast<uint64_t>(k) * t.bytes, tw, Layout::as_stored, 0};
            ++shards;
        } else if (parse_expert(n, layer, expert, proj, kind)) {
            if (layer < 0 || layer >= L || expert < 0 || expert >= E) return fail("expert tensor out of range: {}", n);
            const int64_t R = proj == 2 ? H : I, K = proj == 2 ? I : H;   // rows (outputs), cols (inputs)
            const uint64_t e = static_cast<uint64_t>(layer * E + expert);
            const uint64_t mat = static_cast<uint64_t>(proj) * static_cast<uint64_t>(I * H);   // matrix's index in units of I*H values
            bool ok = false;
            if (kind == 0) {
                ok = is_shape(t, model::DType::u8, {R, K / 2});
                pl = {p.expert_codes, e * code_bytes + mat / 2, Where::device, Layout::fp4_codes, static_cast<uint32_t>(K)};
            } else if (kind == 1) {
                ok = is_shape(t, model::DType::f8_e4m3, {R, K / 16});
                pl = {p.expert_scales, e * scale_bytes + mat / 16, Where::device, Layout::fp4_scales, static_cast<uint32_t>(K)};
            } else {
                ok = t.dtype == model::DType::f32 && t.ndim == 0;
                pl = {kind == 2 ? p.expert_scale2 : p.expert_input_scale, (e * 3 + proj) * 4, Where::device, Layout::as_stored, 0};
            }
            if (!ok) return fail("{} is {} {}", n, model::dtype_name(t.dtype), t.shape_text());
            uint8_t& f = filled[(e * 3 + proj) * 4 + kind];
            if (f++) return fail("{} appears twice", n);
        } else {
            Region& r = p.regions[dense];
            r.bytes = align_up(r.bytes, kAlign);
            pl = {dense, r.bytes, Where::device, Layout::as_stored, 0};
            r.bytes += t.bytes;
        }
    }
    if (p.regions[p.embedding_region].bytes == 0) return fail("the checkpoint has no embed_tokens");
    if (shards != c.split_ngram_parts) return fail("{} n-gram shards found, config says {}", shards, c.split_ngram_parts);
    if (!options.skip_ngram) p.regions[p.ngram_region].bytes = static_cast<uint64_t>(shards) * static_cast<uint64_t>(shard_bytes);
    for (size_t i = 0; i < filled.size(); ++i)
        if (!filled[i]) return fail("expert tensor missing: layer {} expert {} matrix {} kind {}", i / 12 / E, i / 12 % E, i / 4 % 3, i % 4);

    // ---- drafter tensors
    if (with_drafter) {
        p.drafter_placed.resize(p.drafter.tensors().size());
        for (size_t i = 0; i < p.drafter.tensors().size(); ++i) {
            const model::TensorInfo& t = p.drafter.tensors()[i];
            if (t.offset % 4 || t.bytes % 4) return fail("drafter tensor {} is not 4-byte aligned", t.name);
            if (t.name.ends_with("_codebook")) {
                const uint32_t r = add_region(p, tt + "drafter " + t.name.substr(t.name.rfind('.') + 1), tw, t.bytes);
                p.drafter_placed[i] = {r, 0, tw, Layout::as_stored, 0};
                p.regions[r].table = true;
            } else {
                Region& r = p.regions[drafter];
                r.bytes = align_up(r.bytes, kAlign);
                p.drafter_placed[i] = {drafter, r.bytes, Where::device, Layout::as_stored, 0};
                r.bytes += t.bytes;
            }
        }
    }

    // ---- the needed byte ranges of every file (main files in name order, then the drafter's)
    struct Item {
        uint64_t offset, bytes;
        const Placed* placed;
    };
    const size_t nmain = p.main.files().size();
    for (const auto& f : p.main.files()) p.files.push_back(f);
    if (with_drafter)
        for (const auto& f : p.drafter.files()) p.files.push_back(f);
    std::vector<std::vector<Item>> per_file(p.files.size());
    auto collect = [&](const model::TensorIndex& idx, const std::vector<Placed>& placed, size_t file_base) {
        for (size_t i = 0; i < idx.tensors().size(); ++i) {
            if (placed[i].where == Where::skip) continue;
            const model::TensorInfo& t = idx.tensors()[i];
            const size_t f = file_base + t.file;
            per_file[f].push_back({t.offset, t.bytes, &placed[i]});
        }
    };
    collect(p.main, p.main_placed, 0);
    if (with_drafter) collect(p.drafter, p.drafter_placed, nmain);

    // ---- read blocks and pieces. Needed tensors closer than 1 MiB are read in one span (skipping a gap costs a
    // request; reading it costs little); spans are cut into aligned blocks.
    const uint64_t B = options.block_bytes;
    for (uint32_t f = 0; f < per_file.size(); ++f) {
        auto& items = per_file[f];
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.offset < b.offset; });
        size_t i = 0;
        while (i < items.size()) {
            size_t j = i + 1;
            uint64_t end = items[i].offset + items[i].bytes;
            while (j < items.size() && items[j].offset <= end + (1u << 20)) end = std::max(end, items[j].offset + items[j].bytes), ++j;
            const uint64_t span_start = items[i].offset & ~4095ull, span_end = align_up(end, 4096);
            size_t k = i;   // first item that may overlap the current block
            for (uint64_t off = span_start; off < span_end; off += B) {
                Chunk ch;
                ch.file = f;
                ch.offset = off;
                ch.bytes = static_cast<uint32_t>(std::min(B, span_end - off));
                ch.need = static_cast<uint32_t>(std::min(off + ch.bytes, end) - off);
                ch.first_piece = static_cast<uint32_t>(p.pieces.size());
                while (k < j && items[k].offset + items[k].bytes <= off) ++k;
                for (size_t m = k; m < j && items[m].offset < off + ch.bytes; ++m) {
                    const Item& it = items[m];
                    const uint64_t s = std::max(it.offset, off), e = std::min(it.offset + it.bytes, off + ch.bytes);
                    if (e <= s) continue;
                    p.pieces.push_back(Piece{it.placed->region, it.placed->offset, s - it.offset, static_cast<uint32_t>(s - off),
                                             static_cast<uint32_t>(e - s), it.placed->layout, it.placed->cols});
                }
                ch.pieces = static_cast<uint32_t>(p.pieces.size()) - ch.first_piece;
                p.max_pieces = std::max(p.max_pieces, ch.pieces);
                p.chunks.push_back(ch);
            }
            i = j;
        }
    }
    return p;
}

std::string LoadStats::steps() const {
    std::string out;
    for (const auto& [what, s] : marks) out += std::format(" {} {:.3f};", what, s);
    return out;
}

std::string LoadStats::text() const {
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    std::string steps = "  steps (s since load began):" + this->steps();
    if (!read_path.empty()) steps += "\n  read path: " + read_path;   // Linux only
    if (!pin_how.empty())   // Linux only
        steps += std::format("\n  pinning: {}: {:.2f} s{}", pin_how, mapped_alloc_s,
                             pin_how.find("beside") != std::string::npos
                                 ? std::format(", the reads waited {:.3f} s for it", pin_wait_s)
                                 : std::string());
    return steps + "\n" + std::format(
        "  read {:.2f} GB ({:.2f} GiB) in {} blocks; load {:.2f} s = {:.2f} GB/s end to end\n"
        "  reads {:.2f} s ({:.2f} GB/s while reading); pinning the mapped regions {:.2f} s; waited {:.3f} s for "
        "conversion kernels; tail {:.3f} s\n"
        "  placed: device {:.3f} GiB, mapped {:.3f} GiB\n",
        read_bytes / 1e9, read_bytes / gib, chunks, total_s, gbps(), io_s, io_s > 0 ? read_bytes / io_s / 1e9 : 0.0,
        mapped_alloc_s, gpu_wait_s, tail_s, device_bytes / gib, mapped_bytes / gib);
}

}  // namespace fp4::load
