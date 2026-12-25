// vq_gguf.cpp - see vq_gguf.h.
#include "src/nano/vq_gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>
#include <memory>

namespace fp4::nano::vq {

namespace {

struct Closer {
    void operator()(std::FILE* f) const { std::fclose(f); }
};

// Sequential reads of the header; every read is checked against the file's size.
class Reader {
public:
    explicit Reader(std::FILE* f, uint64_t size) : f_(f), size_(size) {}
    bool bytes(void* p, uint64_t n) {
        if (pos_ + n > size_ || std::fread(p, 1, n, f_) != n) return false;
        pos_ += n;
        return true;
    }
    template <class T>
    bool get(T& v) { return bytes(&v, sizeof v); }
    bool str(std::string& s) {
        uint64_t n = 0;
        if (!get(n) || n > (1u << 20)) return false;
        s.resize(n);
        return bytes(s.data(), n);
    }
    bool skip(uint64_t n) {
        if (pos_ + n > size_ || std::fseek(f_, static_cast<long>(n), SEEK_CUR) != 0) return false;
        pos_ += n;
        return true;
    }
    uint64_t pos() const { return pos_; }

private:
    std::FILE* f_;
    uint64_t size_, pos_ = 0;
};

// GGUF metadata value types.
enum : uint32_t { kU8, kI8, kU16, kI16, kU32, kI32, kF32, kBool, kString, kArray, kU64, kI64, kF64 };

int scalar_size(uint32_t t) {
    switch (t) {
    case kU8: case kI8: case kBool: return 1;
    case kU16: case kI16: return 2;
    case kU32: case kI32: case kF32: return 4;
    case kU64: case kI64: case kF64: return 8;
    default: return 0;
    }
}

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

}  // namespace

const Tensor* File::find(std::string_view name) const {
    const auto it = by_name.find(std::string(name));
    return it == by_name.end() ? nullptr : &tensors[it->second];
}

Result<File> read(const std::filesystem::path& path) {
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(path, ec);
    if (ec) return fail("{}: {}", path.string(), ec.message());
    std::unique_ptr<std::FILE, Closer> fp(std::fopen(path.string().c_str(), "rb"));
    if (!fp) return fail("cannot open {}", path.string());
    Reader r(fp.get(), size);
    File f;
    f.path = path;
    f.size = size;
    char magic[4];
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return fail("{}: not a GGUF file", path.string());
    if (!r.get(version) || version != 3) return fail("{}: GGUF version {}, expected 3", path.string(), version);
    if (!r.get(n_tensors) || !r.get(n_kv) || n_tensors > (1u << 20) || n_kv > (1u << 16))
        return fail("{}: bad GGUF counts", path.string());
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!r.str(key) || !r.get(type)) return fail("{}: metadata {} unreadable", path.string(), i);
        if (type == kString) {
            std::string v;
            if (!r.str(v)) return fail("{}: metadata {} unreadable", path.string(), key);
            f.strings[key] = std::move(v);
        } else if (type == kArray) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!r.get(et) || !r.get(n)) return fail("{}: metadata {} unreadable", path.string(), key);
            for (uint64_t j = 0; j < n; ++j) {
                if (et == kString) {
                    std::string v;
                    if (!r.str(v)) return fail("{}: metadata {} unreadable", path.string(), key);
                } else if (const int sz = scalar_size(et); sz == 0 || !r.skip(static_cast<uint64_t>(sz) * (n - j))) {
                    return fail("{}: metadata {} has an array of type {}", path.string(), key, et);
                } else {
                    break;   // the rest of a scalar array skipped at once
                }
            }
        } else {
            const int sz = scalar_size(type);
            uint64_t v = 0;
            if (sz == 0 || !r.bytes(&v, static_cast<uint64_t>(sz))) return fail("{}: metadata {} of type {}", path.string(), key, type);
            if (type == kI8 && (v & 0x80)) v |= ~uint64_t{0xFF};
            if (type == kI16 && (v & 0x8000)) v |= ~uint64_t{0xFFFF};
            if (type == kI32 && (v & 0x80000000u)) v |= ~uint64_t{0xFFFFFFFFu};
            if (type != kF32 && type != kF64) f.ints[key] = v;
        }
    }
    if (const auto it = f.ints.find("general.alignment"); it != f.ints.end()) f.alignment = static_cast<uint32_t>(it->second);
    if (f.alignment == 0 || (f.alignment & (f.alignment - 1))) return fail("{}: alignment {}", path.string(), f.alignment);
    f.tensors.resize(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Tensor& t = f.tensors[i];
        uint32_t nd = 0;
        if (!r.str(t.name) || !r.get(nd) || nd > 4) return fail("{}: tensor {} unreadable", path.string(), i);
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d)
            if (!r.get(t.dims[d])) return fail("{}: tensor {} unreadable", path.string(), t.name);
        if (!r.get(t.type) || !r.get(t.offset)) return fail("{}: tensor {} unreadable", path.string(), t.name);
    }
    f.data = align_up(r.pos(), f.alignment);
    // Sizes from the offsets: the tensors lie back to back in file order (FORMAT.md: no gaps but alignment padding).
    std::vector<size_t> order(f.tensors.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return f.tensors[a].offset < f.tensors[b].offset; });
    for (size_t k = 0; k < order.size(); ++k) {
        Tensor& t = f.tensors[order[k]];
        const uint64_t end = k + 1 < order.size() ? f.tensors[order[k + 1]].offset : size - f.data;
        if (t.offset % f.alignment || end < t.offset) return fail("{}: tensor {} misplaced", path.string(), t.name);
        t.bytes = end - t.offset;
        t.offset += f.data;
        if (t.offset + t.bytes > size) return fail("{}: tensor {} past the end", path.string(), t.name);
    }
    for (size_t i = 0; i < f.tensors.size(); ++i)
        if (!f.by_name.emplace(f.tensors[i].name, i).second) return fail("{}: tensor {} twice", path.string(), f.tensors[i].name);
    return f;
}

Result<MatHeader> parse_mat(const uint8_t* h, std::string_view name) {
    MatHeader m;
    auto u16 = [&](int o) { uint16_t v; std::memcpy(&v, h + o, 2); return v; };
    auto u32 = [&](int o) { uint32_t v; std::memcpy(&v, h + o, 4); return v; };
    auto u64 = [&](int o) { uint64_t v; std::memcpy(&v, h + o, 8); return v; };
    const bool gvq = std::memcmp(h, "GVQ1", 4) == 0, gvr = std::memcmp(h, "GVR1", 4) == 0;
    if (!gvq && !gvr) return fail("{}: no GVQ1 / GVR1 header", name);
    m.residual = gvr;
    m.index_bits = h[6];
    m.rows = u32(8), m.cols = u32(12), m.k = u32(16), m.book_id = u32(24);
    if (u16(4) != 1 || h[7] != kVec || u32(20) != 1 || u32(28) != 0) return fail("{}: unexpected GVQ1 header fields", name);
    if (gvq) {
        if (m.index_bits != 13 || m.k != kBookRows) return fail("{}: {} bits, K {}", name, m.index_bits, m.k);
        m.gain = u64(32), m.low12 = u64(40), m.high1 = u64(48);
        const uint64_t R = m.rows, C = m.cols;
        if (m.gain != 128 || m.low12 != align_up(128 + 2 * R, 128) || m.high1 != align_up(m.low12 + R * C * 3 / 16, 128))
            return fail("{}: GVQ1 offsets {} {} {}", name, m.gain, m.low12, m.high1);
    } else {
        if (m.index_bits != 8 || m.k != kResBookRows) return fail("{}: residual {} bits, K {}", name, m.index_bits, m.k);
        m.low12 = u64(32);
        if (m.low12 != 128 || u64(40) != 0 || u64(48) != 0) return fail("{}: GVR1 offsets", name);
    }
    m.total = u64(56);
    if (m.cols % kVec) return fail("{}: {} columns", name, m.cols);
    return m;
}

Result<Layer> layout(const File& f, int experts, int latent, int hidden) {
    const std::string& p = f.path.string();
    auto s = [&](const char* k) -> std::string { const auto it = f.strings.find(k); return it == f.strings.end() ? std::string() : it->second; };
    auto i = [&](const char* k) -> int64_t { const auto it = f.ints.find(k); return it == f.ints.end() ? -1 : static_cast<int64_t>(it->second); };
    if (s("general.architecture") != "nemochonk_vq" || s("nemochonk_vq.variant") != "nemochonk-vq8")
        return fail("{}: not a nemochonk-vq8 part", p);
    Layer L;
    L.layer = static_cast<int>(i("nemochonk_vq.layer"));
    L.version = static_cast<int>(i("nemochonk_vq.format_version"));
    if (L.layer < 0 || (L.version != 1 && L.version != 2) || i("nemochonk_vq.index_bits") != 13)
        return fail("{}: layer {}, version {}, index bits {}", p, L.layer, L.version, i("nemochonk_vq.index_bits"));
    // the MTP head's part names its tensors mtp_layers.0.*, whatever layer number its metadata gives
    L.mtp = f.find("mtp_layers.0.vq_codebook") != nullptr;
    const std::string pre = L.mtp ? "mtp_layers.0." : std::format("layers.{}.", L.layer);
    auto want = [&](const std::string& name, uint32_t type, uint64_t d0, uint64_t d1) -> Result<const Tensor*> {
        const Tensor* t = f.find(name);
        if (!t) return fail("{}: no tensor {}", p, name);
        if (t->type != type) return fail("{}: {} has type {:#x}, expected {:#x}", p, name, t->type, type);
        if (t->dims.size() != 2 || t->dims[0] != d0 || t->dims[1] != d1)
            return fail("{}: {} has another shape", p, name);
        return t;
    };
    auto book = want(pre + "vq_codebook", kTypeBook, kVec, kBookRows);
    if (!book) return std::unexpected(book.error());
    L.book = *book;
    if (L.version == 2) {
        auto rb = want(pre + "vq_codebook_residual", kTypeBook, kVec, kResBookRows);
        if (!rb) return std::unexpected(rb.error());
        L.rbook = *rb;
    }
    for (auto* v : {&L.w1, &L.w2, &L.w1r, &L.w2r}) v->assign(static_cast<size_t>(experts), nullptr);
    for (int e = 0; e < experts; ++e) {
        const std::string E = std::format("{}experts.{}.", pre, e);
        // GGUF dims reverse PyTorch's [out][in]: w1 [hidden][latent] -> {latent, hidden}
        auto a = want(E + "w1.weight", kTypeGvq1, static_cast<uint64_t>(latent), static_cast<uint64_t>(hidden));
        auto b = want(E + "w2.weight", kTypeGvq1, static_cast<uint64_t>(hidden), static_cast<uint64_t>(latent));
        if (!a) return std::unexpected(a.error());
        if (!b) return std::unexpected(b.error());
        L.w1[static_cast<size_t>(e)] = *a, L.w2[static_cast<size_t>(e)] = *b;
        if (L.version == 2) {
            auto c = want(E + "w1.weight_residual", kTypeGvr8, static_cast<uint64_t>(latent), static_cast<uint64_t>(hidden));
            auto d = want(E + "w2.weight_residual", kTypeGvr8, static_cast<uint64_t>(hidden), static_cast<uint64_t>(latent));
            if (!c) return std::unexpected(c.error());
            if (!d) return std::unexpected(d.error());
            L.w1r[static_cast<size_t>(e)] = *c, L.w2r[static_cast<size_t>(e)] = *d;
        }
    }
    return L;
}

}  // namespace fp4::nano::vq
