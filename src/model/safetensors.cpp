// safetensors.cpp - the tensor index from the safetensors headers: 8 bytes of header length, a JSON object of
// name -> {dtype, shape, data_offsets}, then the data. Only the headers are read here.
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <format>

#include "src/json/json.h"
#include "src/model/model.h"

namespace fp4::model {

namespace {

#ifdef _WIN32
struct File {
    HANDLE h = INVALID_HANDLE_VALUE;
    ~File() {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
};

Result<void> read_exact(HANDLE h, void* out, uint64_t offset, size_t bytes) {
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(offset);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    DWORD got = 0;
    if (!ReadFile(h, out, static_cast<DWORD>(bytes), &got, &ov) || got != bytes)
        return fail("read of {} bytes at {} failed ({})", bytes, offset, GetLastError());
    return {};
}
#else
struct File {
    int h = -1;
    ~File() {
        if (h >= 0) ::close(h);
    }
};

// The headers come through the page cache (a few MiB a file), unlike the weights (src/load/reader_linux.cpp).
Result<void> read_exact(int fd, void* out, uint64_t offset, size_t bytes) {
    size_t got = 0;
    while (got < bytes) {
        const ssize_t n = ::pread(fd, static_cast<char*>(out) + got, bytes - got, static_cast<off_t>(offset + got));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return fail("read of {} bytes at {} failed ({})", bytes, offset, n < 0 ? errno : 0);
        got += static_cast<size_t>(n);
    }
    return {};
}
#endif

DType parse_dtype(std::string_view s) {
    if (s == "BF16") return DType::bf16;
    if (s == "F16") return DType::f16;
    if (s == "F32") return DType::f32;
    if (s == "U8") return DType::u8;
    if (s == "F8_E4M3") return DType::f8_e4m3;
    if (s == "I64") return DType::i64;
    return DType::other;
}

}  // namespace

std::string_view dtype_name(DType d) noexcept {
    switch (d) {
        case DType::bf16: return "BF16";
        case DType::f16: return "F16";
        case DType::f32: return "F32";
        case DType::u8: return "U8";
        case DType::f8_e4m3: return "F8_E4M3";
        case DType::i64: return "I64";
        default: return "?";
    }
}

size_t dtype_size(DType d) noexcept {
    switch (d) {
        case DType::bf16:
        case DType::f16: return 2;
        case DType::f32: return 4;
        case DType::u8:
        case DType::f8_e4m3: return 1;
        case DType::i64: return 8;
        default: return 0;
    }
}

int64_t TensorInfo::elements() const noexcept {
    int64_t n = 1;
    for (int i = 0; i < ndim; ++i) n *= shape[i];
    return n;
}

std::string TensorInfo::shape_text() const {
    if (ndim == 0) return "scalar";
    std::string s;
    for (int i = 0; i < ndim; ++i) s += (i ? "x" : "") + std::to_string(shape[i]);
    return s;
}

Result<TensorIndex> TensorIndex::open(const std::filesystem::path& dir) {
    TensorIndex index;
    index.dir_ = dir;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec))
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") index.files_.push_back(entry.path());
    if (ec) return fail("cannot list {}: {}", dir.string(), ec.message());
    if (index.files_.empty()) return fail("no .safetensors file in {}", dir.string());
    std::sort(index.files_.begin(), index.files_.end());

    std::string text;
    json::Document doc;
    json::ParseOptions options;
    options.max_nodes = 1u << 23;
    for (uint32_t fi = 0; fi < index.files_.size(); ++fi) {
        const std::filesystem::path& path = index.files_[fi];
        File f;
#ifdef _WIN32
        f.h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f.h == INVALID_HANDLE_VALUE) return fail("cannot open {} ({})", path.string(), GetLastError());
        LARGE_INTEGER size{};
        GetFileSizeEx(f.h, &size);
        const uint64_t file_size = static_cast<uint64_t>(size.QuadPart);
#else
        f.h = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (f.h < 0) return fail("cannot open {} ({})", path.string(), errno);
        struct stat st {};
        if (::fstat(f.h, &st) != 0) return fail("cannot open {} ({})", path.string(), errno);
        const uint64_t file_size = static_cast<uint64_t>(st.st_size);
#endif
        index.file_sizes_.push_back(file_size);
        uint64_t n = 0;
        if (auto r = read_exact(f.h, &n, 0, 8); !r) return fail_with(path.string(), r.error());
        if (n == 0 || 8 + n > file_size || n > (1u << 30)) return fail("{}: bad header length {}", path.string(), n);
        text.resize(n);
        if (auto r = read_exact(f.h, text.data(), 8, n); !r) return fail_with(path.string(), r.error());
        if (!doc.parse(text, options))
            return fail("{}: header is not JSON ({} at byte {})", path.string(), json::message(doc.error().code),
                        doc.error().offset);
        const uint64_t base = 8 + n;
        for (const json::Member& m : doc.root().members()) {
            if (m.key == "__metadata__") continue;
            const json::Value& v = m.value;
            TensorInfo t;
            t.name = std::string(m.key);
            t.dtype = parse_dtype(v["dtype"].as_string());
            if (t.dtype == DType::other) return fail("{}: tensor {} has dtype '{}'", path.string(), t.name, v["dtype"].as_string());
            const auto dims = v["shape"].items();
            if (dims.size() > t.shape.size()) return fail("{}: tensor {} has {} dimensions", path.string(), t.name, dims.size());
            t.ndim = static_cast<uint8_t>(dims.size());
            for (size_t i = 0; i < dims.size(); ++i) {
                if (!dims[i].is_int64() || dims[i].as_int64() < 0) return fail("{}: tensor {} has a bad shape", path.string(), t.name);
                t.shape[i] = dims[i].as_int64();
            }
            const json::Value& offs = v["data_offsets"];
            if (offs.size() != 2 || !offs[size_t{0}].is_int64() || !offs[size_t{1}].is_int64())
                return fail("{}: tensor {} has no data_offsets", path.string(), t.name);
            const int64_t a = offs[size_t{0}].as_int64(), b = offs[size_t{1}].as_int64();
            if (a < 0 || b < a || base + static_cast<uint64_t>(b) > file_size)
                return fail("{}: tensor {} lies outside the file", path.string(), t.name);
            t.bytes = static_cast<uint64_t>(b - a);
            if (t.bytes != static_cast<uint64_t>(t.elements()) * dtype_size(t.dtype))
                return fail("{}: tensor {} has {} bytes for {} elements of {}", path.string(), t.name, t.bytes,
                            t.elements(), dtype_name(t.dtype));
            t.file = fi;
            t.offset = base + static_cast<uint64_t>(a);
            index.tensors_.push_back(std::move(t));
        }
    }
    std::sort(index.tensors_.begin(), index.tensors_.end(), [](const TensorInfo& x, const TensorInfo& y) {
        return x.file != y.file ? x.file < y.file : x.offset < y.offset;
    });
    for (size_t i = 1; i < index.tensors_.size(); ++i) {
        const TensorInfo& p = index.tensors_[i - 1];
        const TensorInfo& t = index.tensors_[i];
        if (p.file == t.file && p.offset + p.bytes > t.offset) return fail("tensors {} and {} overlap", p.name, t.name);
    }
    index.by_name_.reserve(index.tensors_.size());
    for (uint32_t i = 0; i < index.tensors_.size(); ++i)
        if (!index.by_name_.emplace(index.tensors_[i].name, i).second)
            return fail("tensor {} appears twice", index.tensors_[i].name);
    return index;
}

const TensorInfo* TensorIndex::find(std::string_view name) const noexcept {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

uint64_t TensorIndex::total_bytes() const noexcept {
    uint64_t sum = 0;
    for (const TensorInfo& t : tensors_) sum += t.bytes;
    return sum;
}

}  // namespace fp4::model
