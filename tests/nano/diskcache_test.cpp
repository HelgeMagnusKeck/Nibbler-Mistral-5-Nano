// diskcache_test.cpp - nano_diskcache_test: conversations kept across a restart (lever 65, src/nano/README.md
// "Conversations kept across a restart") through fp4::Engine on a truncated model (blocks 0-4, two of them with
// attention, and the head): an engine answers some turns and closes, another one opens on the same folder and answers the
// next ones. Everything is compared with one engine that never closed (tokens, the bits of every logprob, the cached
// counts, with --mtp the head's drafts) and, where the prompt resumes from a snapshot or not at all, with a cold read.
//   restart   4 conversations (1,500 / 700 / 40 ids, one with a cache_salt, one with a picture of 4 rows), a clean stop,
//             a prompt sent again, their 4 next turns from the files; an edit inside the first one; that turn sent again
//   other     the files read by an engine with other slots, context, prompt chunk, snapshots and one KV pool: a part of
//             a conversation (its file stays), then all of it
//   damage    cut, damaged and foreign files at the start; a damaged block and a damaged state found when a request reads
//             them: deleted, the request reads cold; a file of another server and other files stay
//   limit     the cap: the newest conversation only; older files stay while there is room; another version's go
//   private   the folder and the files are the current user's alone
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 180 build\<name>\bin\nano_diskcache_test.exe [--models dir] [--dir D]
//      [--mtp N] [--trunk8 1 --prompt-a8 2 --prompt-moe4 1 --moe-sparse 1 --kv8 1 ...]
// D: a folder of the test's own (default nano-disk-store-test beside the program); it is deleted first and at the end.
#ifdef _WIN32
#include <windows.h>
#include <aclapi.h>
#else
#include <sys/stat.h>
#endif

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/nano/dims.h"
#include "src/nano/disk_store.h"
#include "src/nano/engine.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;
namespace fs = std::filesystem;
using Ids = std::vector<int32_t>;

int failures = 0, checks = 0;
bool check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    return ok;
}

class TestSink final : public Sink {
public:
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> inf) override {
        std::lock_guard lock(mu_);
        out.insert(out.end(), ids.begin(), ids.end());
        info.insert(info.end(), inf.begin(), inf.end());
    }
    void done(Finish f) override {
        std::lock_guard lock(mu_);
        fin = f, finished = true;
        cv_.notify_all();
    }
    bool wait() {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(60), [&] { return finished; });
    }
    Ids out;
    std::vector<TokenInfo> info;
    Finish fin;

private:
    std::mutex mu_;
    std::condition_variable cv_;
    bool finished = false;
};

struct Got {
    Ids out;
    std::vector<TokenInfo> info;
    int cached = -1;
    Ids drafts;   // with --mtp: the head's own, before the oracle's take their place
};

const Ids* g_oracle = nullptr;   // --mtp: the running request's tokens, its drafts (every fifth wrong)
Ids* g_record = nullptr;
uint16_t* g_rows = nullptr;      // the picture's 4 rows on the device

struct Req {
    const char* name;
    Ids ids;
    std::string salt;
    bool picture = false;
};

bool ask(Engine& e, const Req& q, Got& g, const Ids* oracle) {
    RequestSpec r;
    r.ids = q.ids;
    r.sampling.temperature = 0.0f;
    r.max_tokens = 14;
    r.cache_salt = q.salt;
    r.top_logprobs = 0;
    MediaRows m;
    if (q.picture) {
        m.cell = 5, m.gh = 2, m.gw = 2, m.key = 0x5eed0123456789abull, m.rows = g_rows;
        r.media = std::span<const MediaRows>(&m, 1);
    }
    g = Got{};
    g_oracle = oracle, g_record = &g.drafts;
    TestSink s;
    if (auto id = e.submit(r, &s); !id) return check(false, std::format("submit {}: {}", q.name, id.error().message));
    const bool done = s.wait();
    g_oracle = nullptr, g_record = nullptr;
    if (!done || s.fin.reason == FinishReason::error)
        return check(false, std::format("{}: {}", q.name, !done ? "did not finish" : s.fin.error ? s.fin.error : "error"));
    g.out = s.out, g.info = s.info, g.cached = s.fin.cached_tokens;
    return true;
}

bool same(const Got& a, const Got& b) {
    if (a.out.empty() || a.out != b.out || a.info.size() != a.out.size() || b.info.size() != b.out.size() || a.drafts != b.drafts) return false;
    for (size_t t = 0; t < a.info.size(); ++t)
        if (std::memcmp(&a.info[t].logprob, &b.info[t].logprob, sizeof(float)) != 0) return false;
    return true;
}

Ids doc(int n, int seed, int at = -1) {
    Ids d = {1};
    for (int k = 1; k < n; ++k) d.push_back(1000 + static_cast<int>((static_cast<int64_t>(k) * 7919 + seed * 104729LL) % 50000));
    if (at >= 0) d[static_cast<size_t>(at)] = 99;
    return d;
}

Ids cat(std::initializer_list<Ids> parts) {
    Ids v;
    for (const Ids& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}

std::vector<fs::path> stored(const fs::path& dir) {
    std::vector<fs::path> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec))
        if (e.path().extension() == nano::kDiskExt) out.push_back(e.path());
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<uint8_t> slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::vector<uint8_t> b(static_cast<size_t>(fs::file_size(p)));
    f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size()));
    return b;
}

void spill(const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

uint32_t u32_at(const std::vector<uint8_t>& b, size_t at) {
    uint32_t v = 0;
    if (b.size() >= at + 4) std::memcpy(&v, b.data() + at, 4);
    return v;
}

// A stored file's salt and token count (disk_store.cpp: 36 fixed bytes, the fingerprint, two sizes, the salt, the
// prompt and the stamp, the tokens)
std::string salt_of(const std::vector<uint8_t>& b, uint32_t* tokens) {
    const size_t at = 40 + u32_at(b, 36) + 16;
    const uint32_t n = u32_at(b, at);
    *tokens = u32_at(b, at + 4 + n + 12);
    return b.size() < at + 4 + n ? "?" : std::string(reinterpret_cast<const char*>(b.data() + at + 4), n);
}

void reseal(std::vector<uint8_t>& b) {   // the header's sum again after an edit of it
    const uint64_t sum = nano::disk_sum(b.data() + 32, u32_at(b, 12) - 32);
    std::memcpy(b.data() + 24, &sum, 8);
}

// Only the current user may open it.
bool is_private(const fs::path& p, std::string* what) {
#ifdef _WIN32
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    PSID owner = nullptr;
    if (GetNamedSecurityInfoW(p.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | OWNER_SECURITY_INFORMATION, &owner, nullptr, &dacl, nullptr, &sd) !=
        ERROR_SUCCESS)
        return *what = "no security descriptor", false;
    SECURITY_DESCRIPTOR_CONTROL ctl = 0;
    DWORD rev = 0;
    GetSecurityDescriptorControl(sd, &ctl, &rev);
    HANDLE tok = nullptr;
    OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok);
    uint8_t user[256];
    DWORD n = 0;
    const bool got = GetTokenInformation(tok, TokenUser, user, sizeof user, &n) != 0;
    CloseHandle(tok);
    bool mine = got && dacl && dacl->AceCount == 1;
    void* ace = nullptr;
    if (mine && GetAce(dacl, 0, &ace)) {
        const auto* a = static_cast<const ACCESS_ALLOWED_ACE*>(ace);
        mine = a->Header.AceType == ACCESS_ALLOWED_ACE_TYPE &&
               EqualSid(const_cast<DWORD*>(&a->SidStart), reinterpret_cast<const TOKEN_USER*>(user)->User.Sid);
    }
    *what = std::format("{} entries, protected {}", dacl ? dacl->AceCount : -1, (ctl & SE_DACL_PROTECTED) != 0);
    LocalFree(sd);
    return mine && (ctl & SE_DACL_PROTECTED) != 0;
#else
    struct stat st {};
    if (::stat(p.c_str(), &st) != 0) return *what = "no stat", false;
    *what = std::format("mode {:o}", st.st_mode & 0777);
    return (st.st_mode & 077) == 0;
#endif
}

using EnginePtr = std::unique_ptr<Engine>;
EnginePtr open(const nano::EngineOptions& o, const char* what) {
    std::printf("-- %s\n", what);
    std::fflush(stdout);
    auto e = nano::open_engine(o);
    if (!e) return check(false, std::format("open ({}): {}", what, e.error().message)), nullptr;
    return std::move(*e);
}

int run(int argc, char** argv) {
    nano::EngineOptions o;
    int mtp = 0;
    fs::path dir = fs::path(argv[0]).parent_path() / "nano-disk-store-test";
    o.end_block = 5;
    o.max_context = 4096;
    o.slots = 4;
    o.prompt_chunk = 512;
    o.snapshots = 3;
    o.snap_stride = 512;
    o.version = "test 1";
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const char* v = argv[i + 1];
        if (a == "--models") o.model_dir = v;
        else if (a == "--dir") dir = v;
        else if (a == "--mtp") mtp = std::atoi(v);
        else if (a == "--blocks") o.end_block = std::atoi(v);
        else if (a == "--trunk8") o.trunk8 = std::atoi(v) != 0;
        else if (a == "--router8") o.router8 = std::atoi(v) != 0;   // with --trunk8 1
        else if (a == "--head8") o.head8 = std::atoi(v) != 0;
        else if (a == "--prompt-a8") o.prompt_a8 = std::atoi(v);
        else if (a == "--prompt-moe4") o.prompt_moe4 = std::atoi(v) != 0;
        else if (a == "--moe-sparse") o.moe_sparse = std::atoi(v) != 0;
        else if (a == "--kv8") o.kv8 = std::atoi(v) != 0;
        else if (a == "--trunk4") o.trunk4 = static_cast<unsigned>(std::atoi(v));
        else if (a == "--prompt-t4x2") o.prompt_t4x2 = std::atoi(v) != 0;
        else return std::printf("unknown option %s\n", a.c_str()), 2;
    }
    o.mtp = mtp;
    o.test_drafts = [](SlotId, int32_t generated, std::span<int32_t> d) {
        if (g_record) g_record->insert(g_record->end(), d.begin(), d.end());
        if (!g_oracle) return;
        for (size_t k = 0; k < d.size(); ++k) {
            const size_t t = static_cast<size_t>(generated) + k;
            if (t < g_oracle->size()) d[k] = t % 5 == 3 ? (*g_oracle)[t] + 1 : (*g_oracle)[t];
        }
    };
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("blocks 0-%d, trunk8 %d, prompt_a8 %d, prompt_moe4 %d, moe_sparse %d, kv8 %d, trunk4 %u, prompt_t4x2 %d, mtp %d\n", o.end_block - 1,
                o.trunk8, o.prompt_a8, o.prompt_moe4, o.moe_sparse, o.kv8, o.trunk4, o.prompt_t4x2, mtp);

    // the requests: 0-3 before the restart, 4-7 their next turns, 8 an edit of the first at 1,200 (from a snapshot
    // before it), 9 the first's second turn again, 10 a new text after its first 1,100 ids, 11 its third turn
    const Ids u2 = doc(30, 5), u3 = doc(25, 6);
    std::vector<Req> reqs = {{"A1", doc(1500, 1), ""},
                             {"B1", doc(700, 2), "salt"},
                             {"C1", doc(40, 3), ""},
                             {"P1", doc(120, 4), "", true}};
    reqs[0].ids[300] = 3;   // [INST]: the end of the system head, a snapshot point
    for (int c = 0; c < 2; ++c)   // 2 x 2 rows, each line and its separator from cell 5 on
        for (int k = 0; k < 2; ++k) reqs[3].ids[static_cast<size_t>(5 + c * 3 + k)] = text::tekken::kImg;
    reqs.resize(12);
    std::vector<Got> plain(12), ref(12);
    const auto build = [&](size_t k, const std::vector<Got>& g) {
        const auto next = [&](size_t of, const char* name, const Ids& u) { return Req{name, cat({reqs[of].ids, g[of].out, u}), reqs[of].salt, reqs[of].picture}; };
        if (k == 4) reqs[k] = next(0, "A2", u2);
        if (k == 5) reqs[k] = next(1, "B2", u2);
        if (k == 6) reqs[k] = next(2, "C2", u2);
        if (k == 7) reqs[k] = next(3, "P2", u2);
        if (k == 8) reqs[k] = {"A1 edited at 1,200", reqs[0].ids, ""}, reqs[k].ids[1200] = 99;
        if (k == 9) reqs[k] = reqs[4], reqs[k].name = "A2 again";
        if (k == 10) reqs[k] = {"D", cat({Ids(reqs[0].ids.begin(), reqs[0].ids.begin() + 1100), doc(200, 7)}), ""};
        if (k == 11) reqs[k] = next(9, "A3", u3);
    };
    {   // the one engine that never closes; with --mtp first plain decoding for the oracle
        for (int pass = mtp > 0 ? 0 : 1; pass < 2; ++pass) {
            nano::EngineOptions r = o;
            if (pass == 0) r.mtp = 0;
            EnginePtr e = open(r, pass == 0 ? "no drafts, no restart (the oracle's tokens)" : "no restart, the store off");
            if (!e) return 1;
            if (!g_rows) {   // the CUDA context is there now
                std::vector<uint16_t> h(4 * nano::kDim);
                for (size_t i = 0; i < h.size(); ++i) {
                    const float v = 0.02f * static_cast<float>(static_cast<int>(i * 7919 % 201) - 100) / 100.0f;
                    uint32_t b = 0;
                    std::memcpy(&b, &v, 4);
                    h[i] = static_cast<uint16_t>(b >> 16);
                }
                if (cudaMalloc(&g_rows, h.size() * 2) != cudaSuccess || cudaMemcpy(g_rows, h.data(), h.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess)
                    return check(false, "picture rows on the device"), 1;
            }
            for (size_t k = 0; k < 12; ++k) {
                build(k, pass == 0 ? plain : ref);
                if (!ask(*e, reqs[k], (pass == 0 ? plain : ref)[k], pass == 1 && mtp > 0 ? &plain[k].out : nullptr)) return 1;
            }
        }
        check(!fs::exists(dir), "the store off: no folder made");
    }
    const auto oracle = [&](size_t k) { return mtp > 0 ? &plain[k].out : nullptr; };
    const auto against = [&](const char* tag, size_t k, const Got& g, const std::vector<Got>& want, const char* of) {
        check(same(g, want[k]) && g.cached == want[k].cached,
              std::format("{}: {} ({} ids{}{}): the tokens, logprob bits{} and cached count ({}, got {}) of {}", tag, reqs[k].name, reqs[k].ids.size(),
                          reqs[k].salt.empty() ? "" : ", salted", reqs[k].picture ? ", a picture" : "", mtp > 0 ? ", drafts" : "", want[k].cached,
                          g.cached, of));
    };
    std::vector<Got> cold(12);
    {
        nano::EngineOptions r = o;
        r.cache = false;
        EnginePtr e = open(r, "cold reads");
        if (!e) return 1;
        for (const size_t k : {size_t{5}, size_t{6}, size_t{10}})
            if (!ask(*e, reqs[k], cold[k], oracle(k))) return 1;
    }

    // ---- restart
    o.kv_disk_dir = dir.string();
    std::vector<uint8_t> file_b, file_c;
    fs::path name_b, name_c;
    {
        EnginePtr e = open(o, "restart: before");
        if (!e) return 1;
        for (size_t k = 0; k < 4; ++k) {
            Got g;
            if (!ask(*e, reqs[k], g, oracle(k))) return 1;
            against("restart", k, g, ref, "the engine without the store");
        }
    }
    check(stored(dir).size() == 4, std::format("restart: the stop wrote {} files (expected 4)", stored(dir).size()));
    std::string what;
    check(is_private(dir, &what), "private: the folder (" + what + ")");
    for (const fs::path& p : stored(dir)) {
        const std::vector<uint8_t> b = slurp(p);
        uint32_t n = 0;
        const std::string salt = salt_of(b, &n);
        if (salt == "salt") file_b = b, name_b = p.filename();
        else if (n < 100) file_c = b, name_c = p.filename();
        if (salt == "salt") check(is_private(p, &what), "private: a file (" + what + ")");
    }
    if (!check(!file_b.empty() && !file_c.empty(), "restart: B's and C's files found")) return 1;
    {
        EnginePtr e = open(o, "restart: after");
        if (!e) return 1;
        Got g;
        Req r = reqs[5];
        r.salt = "other";
        if (!ask(*e, r, g, oracle(5))) return 1;
        check(g.cached == 0 && stored(dir).size() == 4, std::format("restart: B2 with another cache_salt reads cold ({} cached), the files stay", g.cached));
        // the prompt of a stored conversation again: its end lies past the prompt, so the tail (2 tokens before its end)
        if (!ask(*e, reqs[3], g, oracle(3))) return 1;
        check(same(g, ref[3]) && g.cached == static_cast<int>(reqs[3].ids.size()) - 2,
              std::format("restart: P1 again: from the stored tail at {} (expected {}), the tokens{} and logprob bits of the first time", g.cached,
                          reqs[3].ids.size() - 2, mtp > 0 ? ", drafts" : ""));
    }
    check(stored(dir).size() == 5, std::format("restart: P1's conversation, the same tokens again, is one file ({} in all, expected 5)", stored(dir).size()));
    // (that request's conversation is stored now too: its slot would change the choices below)
    for (const fs::path& p : stored(dir)) {
        uint32_t n = 0;
        if (salt_of(slurp(p), &n) == "other") fs::remove(p, ec);
    }
    {
        EnginePtr e = open(o, "restart: after");
        if (!e) return 1;
        for (size_t k = 4; k < 10; ++k) {
            Got g;
            if (!ask(*e, reqs[k], g, oracle(k))) return 1;
            against("restart", k, g, ref, "the engine that never closed");
            if (k == 4) check(stored(dir).size() == 3, std::format("restart: a conversation taken whole leaves the store ({} files, expected 3)", stored(dir).size()));
        }
        check(stored(dir).empty(), std::format("restart: {} files left after their next turns (expected 0)", stored(dir).size()));
    }

    // ---- other options of the same bits
    {
        nano::EngineOptions r = o;
        r.slots = 2, r.max_context = 3000, r.prompt_chunk = 256, r.snapshots = 1, r.kv_pool = true;
        const size_t files = stored(dir).size();
        EnginePtr e = open(r, "other: 2 slots, context 3,000, chunks of 256, 1 snapshot, one KV pool");
        if (!e) return 1;
        Got g;
        if (!ask(*e, reqs[10], g, oracle(10))) return 1;
        check(same(g, cold[10]) && g.cached > 0 && g.cached == ref[10].cached && stored(dir).size() == files,
              std::format("other: D (shares 1,100 ids): from the stored snapshot at {} (the engine that never closed: {}), the tokens{} and logprob bits of a cold read; the "
                          "file stays ({} of {})",
                          g.cached, ref[10].cached, mtp > 0 ? ", drafts" : "", stored(dir).size(), files));
        if (!ask(*e, reqs[11], g, oracle(11))) return 1;
        check(same(g, ref[11]) && g.cached == static_cast<int>(reqs[9].ids.size() + ref[9].out.size()) - 1 && stored(dir).size() == files - 1,
              std::format("other: A3 ({} ids): from the stored end ({} cached), the tokens{} and logprob bits of the engine that never closed; its file is gone "
                          "({} left)",
                          reqs[11].ids.size(), g.cached, mtp > 0 ? ", drafts" : "", stored(dir).size()));
    }

    // ---- damage
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    {
        std::vector<uint8_t> b = file_b;
        const size_t head = u32_at(b, 12);
        b[head + 5 * 1000] ^= 1;
        spill(dir / name_b, b);   // a cache row's bit: found by the request
        b = file_c;
        b[b.size() - 4096 * 2] ^= 1;
        spill(dir / name_c, b);   // the last state's
        b = file_b;
        b.resize(b.size() - 4096);
        spill(dir / "00.nnkv", b);
        b = file_b;
        b[200] ^= 1;
        spill(dir / "01.nnkv", b);
        b = file_b;
        b[40] ^= 1, reseal(b);   // another fingerprint
        spill(dir / "02.nnkv", b);
        spill(dir / "03.nnkv", {});
        spill(dir / "04.nnkv.tmp", file_c);
        spill(dir / "05.nkv", {1, 2, 3});
        spill(dir / "notes.txt", {4});
        const fs::path foreign = dir / u8"\u65e5\u672c.nnkv";   // a name many code pages cannot hold
        spill(foreign, {5});
        EnginePtr e = open(o, "damage");
        if (!e) return 1;
        check(fs::exists(foreign), "damage: a file with a name outside the code page stays");
        fs::remove(foreign, ec);
        check(stored(dir).size() == 2 && !fs::exists(dir / "04.nnkv.tmp"),
              std::format("damage: cut, empty, damaged header, other fingerprint and an unfinished write deleted at the start ({} files left, expected 2)",
                          stored(dir).size()));
        for (const size_t k : {size_t{5}, size_t{6}}) {
            Got g;
            if (!ask(*e, reqs[k], g, oracle(k))) return 1;
            check(same(g, cold[k]) && g.cached == 0 && stored(dir).size() == (k == 5 ? 1u : 0u),
                  std::format("damage: {} with a damaged {}: reads cold ({} cached), the bits of a cold read; the file is gone ({} left)", reqs[k].name,
                              k == 5 ? "block" : "state", g.cached, stored(dir).size()));
        }
        check(fs::exists(dir / "05.nkv") && fs::exists(dir / "notes.txt"), "damage: files that are not this store's stay");
    }

    // ---- limit
    fs::remove_all(dir, ec);
    {
        nano::EngineOptions r = o;
        const double one = static_cast<double>(file_c.size());
        r.kv_disk_gib = 1.5 * one / 1073741824.0;
        EnginePtr e = open(r, "limit: room for one short conversation");
        if (!e) return 1;
        Got g;
        if (!ask(*e, reqs[3], g, nullptr) || !ask(*e, reqs[2], g, nullptr)) return 1;
        e.reset();
        auto files = stored(dir);
        check(files.size() == 1 && files[0].filename() == name_c && slurp(files[0]).size() == file_c.size(),
              std::format("limit: two conversations, {} stored: the newer one", files.size()));
        r.kv_disk_gib = 2.5 * one / 1073741824.0;
        e = open(r, "limit: room for two");
        if (!e || !ask(*e, reqs[3], g, nullptr)) return 1;
        e.reset();
        check(stored(dir).size() == 2 && fs::exists(dir / name_c), std::format("limit: the unread older file stays beside the new one ({} files)", stored(dir).size()));
        r.kv_disk_gib = 1.5 * one / 1073741824.0;
        const Req q = {"E1", doc(40, 9), ""};
        e = open(r, "limit: room for one again");
        if (!e || !ask(*e, q, g, nullptr)) return 1;
        e.reset();
        files = stored(dir);
        check(files.size() == 1 && files[0].filename() != name_c, std::format("limit: the older files give way to the new one ({} left)", files.size()));
        r.version = "test 2";
        e = open(r, "another version");
        if (!e) return 1;
        check(stored(dir).empty(), "limit: a file of another server version is deleted at the start");
    }
    fs::remove_all(dir, ec);
    if (g_rows) cudaFree(g_rows);
    std::printf("%s: %d checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
