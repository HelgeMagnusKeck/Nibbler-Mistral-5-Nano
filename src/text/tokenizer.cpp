// Loading tekken.json, the encode variants with and without special tokens, decoding and the UTF-8 stream.
// The pre-split scanner is split.h, the merging bpe.cpp.
#include "src/text/tokenizer.h"

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "src/json/json.h"
#include "src/text/hash.h"
#include "src/text/split.h"
#include "src/text/utf8.h"

namespace fp4::text {

namespace {

// tekken.json config.pattern, which split.h implements by hand (10-tokenizer.md section 4).
constexpr std::string_view kPattern =
    R"pat([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)pat";

constexpr TokenId kBase = tekken::kVocab - tekken::kSpecialCount;   // 261144 base tokens
constexpr std::size_t kMaxTokenBytes = 16383;                        // the 14 length bits of a slot

// The special tokens the chat format and the engine name by id (tokenizer.h).
constexpr struct {
    TokenId id;
    std::string_view name;
} kNamed[] = {
    {tekken::kUnk, "<unk>"},
    {tekken::kBos, "<s>"},
    {tekken::kEos, "</s>"},
    {tekken::kInst, "[INST]"},
    {tekken::kInstEnd, "[/INST]"},
    {tekken::kTools, "[AVAILABLE_TOOLS]"},
    {tekken::kToolsEnd, "[/AVAILABLE_TOOLS]"},
    {tekken::kToolResults, "[TOOL_RESULTS]"},
    {tekken::kToolResultsEnd, "[/TOOL_RESULTS]"},
    {tekken::kToolCalls, "[TOOL_CALLS]"},
    {tekken::kImg, "[IMG]"},
    {tekken::kPad, "<pad>"},
    {tekken::kImgBreak, "[IMG_BREAK]"},
    {tekken::kImgEnd, "[IMG_END]"},
    {tekken::kSystem, "[SYSTEM_PROMPT]"},
    {tekken::kSystemEnd, "[/SYSTEM_PROMPT]"},
    {tekken::kArgs, "[ARGS]"},
    {tekken::kCallId, "[CALL_ID]"},
    {tekken::kThink, "[THINK]"},
    {tekken::kThinkEnd, "[/THINK]"},
    {tekken::kSettings, "[MODEL_SETTINGS]"},
    {tekken::kSettingsEnd, "[/MODEL_SETTINGS]"},
};

#ifdef _WIN32
bool read_file(const std::string& path, std::vector<char>& out, std::string* error) {
    const int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(), static_cast<int>(path.size()), nullptr, 0);
    std::wstring wpath(static_cast<std::size_t>(wn > 0 ? wn : 0), L'\0');
    if (wn <= 0 || MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), wpath.data(), wn) != wn) {
        *error = "bad path " + path;
        return false;
    }
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        *error = "cannot open " + path;
        return false;
    }
    LARGE_INTEGER size{};
    bool ok = GetFileSizeEx(h, &size) && size.QuadPart >= 0 && size.QuadPart < (1ll << 30);
    if (ok) {
        out.resize(static_cast<std::size_t>(size.QuadPart));
        DWORD got = 0;
        ok = ReadFile(h, out.data(), static_cast<DWORD>(out.size()), &got, nullptr) && got == out.size();
    }
    CloseHandle(h);
    if (!ok) *error = "cannot read " + path;
    return ok;
}
#else
// Linux: the path is bytes as they are (no "bad path"); open, the size from fstat, read until all of it is there.
bool read_file(const std::string& path, std::vector<char>& out, std::string* error) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        *error = "cannot open " + path;
        return false;
    }
    struct stat st{};
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 && st.st_size < (1ll << 30);
    if (ok) {
        out.resize(static_cast<std::size_t>(st.st_size));
        std::size_t got = 0;
        while (got < out.size()) {  // read may return less than asked for, or stop for a signal
            const ssize_t n = read(fd, out.data() + got, out.size() - got);
            if (n > 0) got += static_cast<std::size_t>(n);
            else if (n == 0 || errno != EINTR) break;
        }
        ok = got == out.size();
    }
    close(fd);
    if (!ok) *error = "cannot read " + path;
    return ok;
}
#endif

struct Base64Table {
    std::int8_t v[256];
};
constexpr Base64Table make_base64() {
    Base64Table t{};
    for (int i = 0; i < 256; ++i) t.v[i] = -1;
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) t.v[static_cast<unsigned char>(a[i])] = static_cast<std::int8_t>(i);
    return t;
}
constexpr Base64Table kBase64 = make_base64();

// Strict standard base64 with '=' padding (Python's b64decode of what tekken.json holds): appends the bytes to out,
// false if `s` is not that.
bool base64_decode(std::string_view s, std::vector<char>& out) {
    if (s.empty() || s.size() % 4 != 0) return false;
    const auto* q = reinterpret_cast<const unsigned char*>(s.data());
    const std::size_t groups = s.size() / 4;
    for (std::size_t g = 0; g < groups; ++g, q += 4) {
        const int a = kBase64.v[q[0]], b = kBase64.v[q[1]], c = kBase64.v[q[2]], d = kBase64.v[q[3]];
        if ((a | b | c | d) >= 0) {
            out.push_back(static_cast<char>(a << 2 | b >> 4));
            out.push_back(static_cast<char>((b & 15) << 4 | c >> 2));
            out.push_back(static_cast<char>((c & 3) << 6 | d));
            continue;
        }
        if (g + 1 != groups || a < 0 || b < 0) return false;
        if (q[2] == '=' && q[3] == '=') {
            out.push_back(static_cast<char>(a << 2 | b >> 4));
        } else if (c >= 0 && q[3] == '=') {
            out.push_back(static_cast<char>(a << 2 | b >> 4));
            out.push_back(static_cast<char>((b & 15) << 4 | c >> 2));
        } else {
            return false;
        }
    }
    return true;
}

// '<' ... '>' or '[' ... ']' with the closing character nowhere else: encode_with_special finds a name from its
// opening character to the first closing one after it.
bool bracketed(std::string_view name) {
    if (name.size() < 2) return false;
    const char close = name.front() == '<' ? '>' : name.front() == '[' ? ']' : 0;
    return close != 0 && name.back() == close && name.find(close) == name.size() - 1;
}

}  // namespace

bool Tokenizer::load(std::string_view model_dir, std::string* error) {
    std::string dummy;
    if (error == nullptr) error = &dummy;
    std::string dir(model_dir);
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir.push_back('/');
    const auto fail = [&](std::string why) {
        *error = "tekken.json: " + std::move(why);
        return false;
    };

    std::vector<char> file;
    if (!read_file(dir + "tekken.json", file, error)) return false;
    json::Document doc;
    json::ParseOptions po;
    po.max_depth = 16;
    po.max_nodes = 1u << 23;   // about 1.84 million in this file: 7 per vocabulary entry
    if (!doc.parse(std::string_view(file.data(), file.size()), po))
        return fail(std::string("not JSON (") + json::message(doc.error().code) + " at byte " +
                    std::to_string(doc.error().offset) + ")");
    const json::Value& root = doc.root();
    const json::Value& cfg = root["config"];
    if (cfg["version"].as_string() != "v15") return fail("version is not v15");
    if (cfg["pattern"].as_string() != kPattern) return fail("config.pattern is not the pattern this scanner implements");
    if (!cfg["default_vocab_size"].is_int64() || cfg["default_vocab_size"].as_int64() != tekken::kVocab ||
        !cfg["default_num_special_tokens"].is_int64() ||
        cfg["default_num_special_tokens"].as_int64() != tekken::kSpecialCount)
        return fail("not 262144 ids of which 1000 special");

    std::vector<char> blob;
    blob.reserve(file.size() / 6);
    std::vector<std::uint32_t> offset;
    offset.reserve(tekken::kVocab + 1);
    offset.push_back(0);

    // special tokens: ids 0 .. 999 in order, filled up with <SPECIAL_n> as mistral-common does when fewer are listed
    const std::span<const json::Value> specials = root["special_tokens"].items();
    if (specials.size() > static_cast<std::size_t>(tekken::kSpecialCount)) return fail("more than 1000 special tokens");
    std::vector<TokenId> special_slots(4096, -1);
    std::size_t smin = SIZE_MAX, smax = 0;
    std::string filler;
    for (TokenId id = 0; id < tekken::kSpecialCount; ++id) {
        std::string_view name;
        if (static_cast<std::size_t>(id) < specials.size()) {
            const json::Value& e = specials[static_cast<std::size_t>(id)];
            if (!e["rank"].is_int64() || e["rank"].as_int64() != id || !e["token_str"].is_string())
                return fail("special token " + std::to_string(id) + ": rank out of order or no token_str");
            name = e["token_str"].as_string();
        } else {
            filler = "<SPECIAL_" + std::to_string(id) + ">";
            name = filler;
        }
        if (!bracketed(name) || name.size() > 64)
            return fail("special token " + std::to_string(id) + " is not <...> or [...] with one closing character");
        smin = std::min(smin, name.size());
        smax = std::max(smax, name.size());
        blob.insert(blob.end(), name.begin(), name.end());
        offset.push_back(static_cast<std::uint32_t>(blob.size()));
        const std::uint64_t h = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
        for (std::size_t i = h & 4095;; i = (i + 1) & 4095) {
            if (special_slots[i] < 0) {
                special_slots[i] = id;
                break;
            }
            const TokenId o = special_slots[i];
            if (std::string_view(blob.data() + offset[o], offset[o + 1] - offset[o]) == name)
                return fail("two special tokens are named " + std::string(name));
        }
    }
    for (const auto& [id, name] : kNamed)
        if (std::string_view(blob.data() + offset[id], offset[id + 1] - offset[id]) != name)
            return fail("special token " + std::to_string(id) + " is not " + std::string(name));

    // base tokens: ranks 0 .. 261143 in file order, id = rank + 1000; a longer list is cut as mistral-common cuts it
    const std::span<const json::Value> vocab = root["vocab"].items();
    if (vocab.size() < static_cast<std::size_t>(kBase))
        return fail(std::to_string(vocab.size()) + " base tokens, expected " + std::to_string(kBase));
    std::size_t max_len = 0;
    for (TokenId r = 0; r < kBase; ++r) {
        const json::Value& e = vocab[static_cast<std::size_t>(r)];
        const std::size_t before = blob.size();
        if (!e["rank"].is_int64() || e["rank"].as_int64() != r || !base64_decode(e["token_bytes"].as_string(), blob))
            return fail("vocab entry " + std::to_string(r) + ": rank out of order or token_bytes not base64");
        const std::size_t len = blob.size() - before;
        if (len > kMaxTokenBytes) return fail("token " + std::to_string(r) + " is longer than 16383 bytes");
        if (r < 256 && (len != 1 || static_cast<unsigned char>(blob[before]) != r))
            return fail("rank " + std::to_string(r) + " is not the single byte " + std::to_string(r));
        max_len = std::max(max_len, len);
        offset.push_back(static_cast<std::uint32_t>(blob.size()));
    }

    // bytes -> id: open addressing at load factor below one half
    std::uint32_t size = 1;
    while (size < 2u * static_cast<std::uint32_t>(kBase)) size <<= 1;
    std::vector<Slot> slots(size, Slot{0, 0});
    const std::uint32_t mask = size - 1;
    // hashes first, then the inserts with the slot of a later token prefetched: the table is larger than the caches
    std::vector<std::uint64_t> hashes(static_cast<std::size_t>(kBase));
    for (TokenId r = 0; r < kBase; ++r) {
        const TokenId id = r + tekken::kSpecialCount;
        hashes[r] = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(blob.data() + offset[id]),
                                       offset[id + 1] - offset[id]);
    }
    constexpr TokenId kAhead = 16;
    for (TokenId r = 0; r < kBase; ++r) {
#ifdef _MSC_VER
        if (r + kAhead < kBase) __prefetch(&slots[static_cast<std::uint32_t>(hashes[r + kAhead] >> 32) & mask]);
#else   // GCC's name for the same instruction (prfm pldl1keep)
        if (r + kAhead < kBase) __builtin_prefetch(&slots[static_cast<std::uint32_t>(hashes[r + kAhead] >> 32) & mask]);
#endif
        const TokenId id = r + tekken::kSpecialCount;
        const auto* b = reinterpret_cast<const std::uint8_t*>(blob.data() + offset[id]);
        const std::size_t n = offset[id + 1] - offset[id];
        const std::uint64_t h = hashes[r];
        const auto tag = static_cast<std::uint32_t>(h);
        for (std::uint32_t i = static_cast<std::uint32_t>(h >> 32) & mask;; i = (i + 1) & mask) {
            Slot& s = slots[i];
            if (s.info == 0) {
                s = {tag, static_cast<std::uint32_t>(id) | static_cast<std::uint32_t>(n) << kIdBits};
                break;
            }
            if (s.tag == tag && (s.info >> kIdBits) == n &&
                std::memcmp(blob.data() + offset[s.info & kIdMask], b, n) == 0)
                return fail("token " + std::to_string(id) + " repeats token " + std::to_string(s.info & kIdMask));
        }
    }

    blob.shrink_to_fit();
    blob_ = std::move(blob);
    offset_ = std::move(offset);
    slots_ = std::move(slots);
    slot_mask_ = mask;
    special_slots_ = std::move(special_slots);
    base_tokens_ = kBase;
    vocab_size_ = tekken::kVocab;
    max_len_ = max_len;
    special_min_ = smin;
    special_max_ = smax;
    for (int b = 0; b < 256; ++b) byte_id_[b] = tekken::kSpecialCount + b;
    return true;
}

TokenId Tokenizer::special_id(std::string_view name) const {
    if (special_slots_.empty() || name.size() < special_min_ || name.size() > special_max_) return -1;
    const std::uint64_t h = detail::hash_bytes(reinterpret_cast<const std::uint8_t*>(name.data()), name.size());
    for (std::size_t i = h & 4095;; i = (i + 1) & 4095) {
        const TokenId id = special_slots_[i];
        if (id < 0) return -1;
        if (token_bytes(id) == name) return id;
    }
}

void Tokenizer::encode(std::string_view text, std::vector<TokenId>& out) const {
    if (vocab_size_ == 0) return;
    if (utf8_valid(text)) {
        encode_valid(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), out);
        return;
    }
    std::string clean;
    clean.reserve(text.size() + text.size() / 2);
    utf8_sanitize(text, clean);
    encode_valid(reinterpret_cast<const std::uint8_t*>(clean.data()), clean.size(), out);
}

void Tokenizer::encode_with_special(std::string_view text, std::vector<TokenId>& out) const {
    if (vocab_size_ == 0) return;
    if (utf8_valid(text)) {
        encode_specials(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), out);
        return;
    }
    // the replacement touches only bytes >= 0x80, so it cannot make or break the (ASCII) name of a special token
    std::string clean;
    clean.reserve(text.size() + text.size() / 2);
    utf8_sanitize(text, clean);
    encode_specials(reinterpret_cast<const std::uint8_t*>(clean.data()), clean.size(), out);
}

void Tokenizer::encode_specials(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const {
    std::size_t seg = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (s[i] != '<' && s[i] != '[') continue;
        const std::uint8_t close = s[i] == '<' ? '>' : ']';
        const std::size_t limit = std::min(n, i + special_max_);
        const void* end = i + 1 < limit ? std::memchr(s + i + 1, close, limit - i - 1) : nullptr;
        if (end == nullptr) continue;
        const std::size_t j = static_cast<std::size_t>(static_cast<const std::uint8_t*>(end) - s) + 1;
        const TokenId id = special_id({reinterpret_cast<const char*>(s + i), j - i});
        if (id < 0) continue;
        encode_valid(s + seg, i - seg, out);
        out.push_back(id);
        seg = j;
        i = j - 1;
    }
    encode_valid(s + seg, n - seg, out);
}

bool Tokenizer::decode(std::span<const TokenId> ids, std::string& out) const {
    bool ok = true;
    for (const TokenId id : ids) {
        if (static_cast<std::uint32_t>(id) >= static_cast<std::uint32_t>(vocab_size_)) {
            ok = false;
            continue;
        }
        out.append(blob_.data() + offset_[id], offset_[id + 1] - offset_[id]);
    }
    return ok;
}

void Utf8Stream::push_bytes(std::string_view bytes, std::string& out) {
    const auto* s = reinterpret_cast<const std::uint8_t*>(bytes.data());
    const std::size_t n = bytes.size();
    std::size_t i = 0;
    // finish the held-back character first: the held bytes are a valid start, so the sequence covers all of them
    while (pending_len_ > 0 && i < n) {
        std::uint8_t tmp[4];
        std::memcpy(tmp, pending_, pending_len_);
        const std::size_t take = std::min<std::size_t>(4 - pending_len_, n - i);
        std::memcpy(tmp + pending_len_, s + i, take);
        std::size_t len;
        const detail::Seq k = detail::utf8_sequence(tmp, pending_len_ + take, &len);
        if (k == detail::Seq::kIncomplete) {
            std::memcpy(pending_ + pending_len_, s + i, take);
            pending_len_ += take;
            return;
        }
        if (k == detail::Seq::kChar) out.append(reinterpret_cast<const char*>(tmp), len);
        else out.append("\xEF\xBF\xBD", 3);
        i += len - pending_len_;
        pending_len_ = 0;
    }
    std::size_t run = i;  // start of bytes that are valid so far and not yet appended
    while (i < n) {
        if (s[i] < 0x80) {
            ++i;
            continue;
        }
        std::size_t len;
        const detail::Seq k = detail::utf8_sequence(s + i, n - i, &len);
        if (k == detail::Seq::kChar) {
            i += len;
            continue;
        }
        out.append(bytes.data() + run, i - run);
        if (k == detail::Seq::kIncomplete) {
            std::memcpy(pending_, s + i, n - i);
            pending_len_ = n - i;
            return;
        }
        out.append("\xEF\xBF\xBD", 3);
        i += len;
        run = i;
    }
    out.append(bytes.data() + run, n - run);
}

void Utf8Stream::finish(std::string& out) {
    if (pending_len_ > 0) out.append("\xEF\xBF\xBD", 3);
    pending_len_ = 0;
}

}  // namespace fp4::text
