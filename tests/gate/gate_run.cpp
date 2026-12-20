// gate_run.cpp - the engine side of the quality gate (design A7): reads every document of the text set G
// (tests/golden/basalt chat, score, copy, agent: prompt ids + output ids) in score mode and writes per position the
// 256 most likely next ids with their log-probabilities, the remaining mass and log p of the actual next token. With
// --ref (a reference file of the same documents) it also writes log p of the reference's 256 ids and the mass
// outside them, which tools/gate/compare.py needs for the KLD. Loads the model: run through tools\gpu.ps1.
//
//   gate_run <out dir> [--set all|chat|score|copy|agent] [--ref <ref dir>] [--stage 1|2|gdn,attn,..] [--null [n]]
//
// --set <other name> --ref <dir>: the documents are those of <dir>/<name>.bin itself (tools/kld writes such a file from
// llama.cpp's KL-divergence base, so Nibbler scores exactly the tokens the reference engine scored).
//
// --null [n]: a null candidate, stage 1 with one weight changed by one ulp (engine NIBBLER_GATE_NULL=n, default 1:
// the first GDN layer's in_proj_a row 0 column 0; other n: a weight of a GDN in_proj picked by a hash of n).
// --fakeq gdn.ab,gdn.qkvz,gdn.out,attn.qkv,attn.o: stage 1 with these parts' weights replaced by their int8-row
// values (engine NIBBLER_GATE_FAKEQ, the audit's emulation; attn.q/k/v/o take .gN .bB .dK @a-b, engine README).
// --stage takes the groups of NIBBLER_STAGE2 (gdn, attn, attn_q, attn_k, attn_v, attn_o, shared, hc, head); the
// engine variable NIBBLER_GATE_LAYERS=a-b moves the attn parts and the shared expert to model layers a..b.
//
// Engine variable of the D3 emulation (tests/gate/README.md "D3 again"; score mode, NIBBLER_SCORE_FORM=prompt):
// NIBBLER_GATE_DFAKE=[mx8|i8g32|cp][w|bf], the K8 chunk products' rows (and with w / bf their weights) emulated.
//
// --force <dir>: forced routing, every position uses the routed experts of <dir>/<set>.experts (the reference's,
// written by every run): the gate's precise form (tests/gate/README.md).
//
// One file per set: <out dir>/<set>.bin and <out dir>/<set>.experts (u32 docs, per document u32 n, u8 [n][40][8]);
// the reference of a set is <ref dir>/<set>.bin (tests/gate/ref: stage 1).
//
// File (little-endian): "NBGATE01", u32 K, u32 docs, u32 flags (1 = gather), u32 meta bytes, meta (JSON text); per
// document u32 name bytes, name, u32 n, i32 tokens[n]; then per document i32 top_id[n][K], f32 top_lp[n][K],
// f32 rest[n], f32 next_lp[n], and with flag 1 f32 gather_lp[n][K], f32 gather_rest[n].
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/json/json.h"

using namespace fp4;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int K = engine::kScoreTop;

struct Doc {
    std::string name;
    std::vector<int32_t> tokens;
    engine::ScoreRows r;
};

bool read_all(const std::filesystem::path& p, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool load_set(const std::string& set, std::vector<Doc>& docs) {
    const std::filesystem::path dir = std::filesystem::path(FP4_REPO_DIR) / "tests/golden/basalt" / set;
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().extension() == ".json") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
        std::string text;
        json::Document d;
        json::ParseOptions po;
        po.max_nodes = 1u << 24;
        if (!read_all(f, text) || !d.parse(text, po)) {
            std::printf("ERROR: cannot read %s\n", f.string().c_str());
            return false;
        }
        Doc doc;
        doc.name = set + "/" + f.stem().string();
        for (const auto& v : d.root()["prompt"]["token_ids"].items()) doc.tokens.push_back(static_cast<int32_t>(v.as_int64()));
        if (const json::Value* o = d.root().find("output"))
            if (const json::Value* t = o->find("token_ids"))
                for (const auto& v : t->items()) doc.tokens.push_back(static_cast<int32_t>(v.as_int64()));
        if (doc.tokens.empty()) {
            std::printf("ERROR: %s has no tokens\n", f.string().c_str());
            return false;
        }
        docs.push_back(std::move(doc));
    }
    return true;
}

template <class T>
void put(std::string& o, const T* p, size_t n) {
    o.append(reinterpret_cast<const char*>(p), n * sizeof(T));
}
void put_u32(std::string& o, uint32_t v) { put(o, &v, 1); }

struct Reader {
    std::string data;
    size_t pos = 0;
    bool ok = true;
    template <class T>
    void get(T* p, size_t n) {
        if (pos + n * sizeof(T) > data.size()) {
            ok = false;
            return;
        }
        std::memcpy(p, data.data() + pos, n * sizeof(T));
        pos += n * sizeof(T);
    }
    uint32_t u32() {
        uint32_t v = 0;
        get(&v, 1);
        return v;
    }
};

// The reference's documents with their top ids (for the gather).
bool read_ref(const std::string& path, std::vector<Doc>& ref) {
    Reader r;
    if (!read_all(path, r.data) || r.data.size() < 24 || r.data.compare(0, 8, "NBGATE01") != 0) {
        std::printf("ERROR: %s is not a gate file\n", path.c_str());
        return false;
    }
    r.pos = 8;
    const uint32_t k = r.u32(), nd = r.u32(), flags = r.u32(), meta = r.u32();
    if (k != static_cast<uint32_t>(K)) return false;
    r.pos += meta;
    ref.resize(nd);
    for (Doc& d : ref) {
        const uint32_t nl = r.u32();
        d.name.resize(nl);
        r.get(d.name.data(), nl);
        d.tokens.resize(r.u32());
        r.get(d.tokens.data(), d.tokens.size());
    }
    for (Doc& d : ref) {
        const size_t n = d.tokens.size();
        d.r.top_id.resize(n * K);
        r.get(d.r.top_id.data(), n * K);
        r.pos += n * K * 4 + n * 8 + (flags & 1 ? n * K * 4 + n * 4 : 0);
    }
    return r.ok;
}

// The routed experts of a run (<set>.experts) for --force: one array per document, checked against the documents.
bool read_experts(const std::string& path, const std::vector<Doc>& docs, std::vector<std::vector<uint8_t>>& out) {
    Reader r;
    if (!read_all(path, r.data)) return false;
    if (r.u32() != docs.size()) return false;
    out.resize(docs.size());
    for (size_t i = 0; i < docs.size(); ++i) {
        const uint32_t n = r.u32();
        if (n != docs[i].tokens.size()) return false;
        out[i].resize(static_cast<size_t>(n) * engine::kLayers * 8);
        r.get(out[i].data(), out[i].size());
    }
    return r.ok && r.pos == r.data.size();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: gate_run <out dir> [--set all|chat|score|copy|agent] [--ref <ref dir>] [--stage 1|2|gdn,attn,..] [--null [n]] [--fakeq parts] [--force <dir>]\n");
        return 2;
    }
    const std::filesystem::path out_dir = argv[1];
    std::string set = "all", ref_dir, force_dir;
    int stage = -1;
    bool null_cand = false;
    std::string null_sel = "1", fakeq;
    for (int i = 2; i < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--null") {   // the null candidate: stage 1 with one weight changed by one ulp (the noise floor)
            null_cand = true;
            if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') null_sel = argv[i + 1];   // --null n
            else --i;
            continue;
        }
        if (i + 1 >= argc) {
            std::printf("option %s needs a value\n", a.c_str());
            return 2;
        }
        const std::string v = argv[i + 1];
        if (a == "--set") set = v;
        else if (a == "--ref") ref_dir = v;
        else if (a == "--fakeq") fakeq = v;
        else if (a == "--force") force_dir = v;
        else if (a == "--stage") {
            if (v == "1") stage = 0;
            else if (v == "2") stage = static_cast<int>(engine::kStageAvailable);
            else {
#ifdef _MSC_VER
                _putenv_s("NIBBLER_STAGE2", v.c_str());
#else
                setenv("NIBBLER_STAGE2", v.c_str(), 1);
#endif
                stage = static_cast<int>(engine::stage2_from_env());
            }
        } else {
            std::printf("unknown option %s\n", a.c_str());
            return 2;
        }
    }
    const std::vector<std::string> sets =
        set == "all" ? std::vector<std::string>{"chat", "score", "copy", "agent"} : std::vector<std::string>{set};
    std::vector<std::vector<Doc>> docs(sets.size()), refs(sets.size());
    std::vector<std::vector<std::vector<uint8_t>>> forced(sets.size());
    size_t longest = 0;
    for (size_t k = 0; k < sets.size(); ++k) {
        // A set that is not one of G's four comes with its reference: the documents are the reference file's own
        // (tools/kld: the token ids another engine scored, so both read exactly the same tokens).
        const bool own_set = sets[k] == "chat" || sets[k] == "score" || sets[k] == "copy" || sets[k] == "agent";
        if (own_set && !load_set(sets[k], docs[k])) return 1;
        if (!own_set && ref_dir.empty()) {
            std::printf("ERROR: the set %s is not one of G's; give --ref <dir> with %s.bin\n", sets[k].c_str(), sets[k].c_str());
            return 1;
        }
        if (!ref_dir.empty()) {
            const std::string rp = (std::filesystem::path(ref_dir) / (sets[k] + ".bin")).string();
            if (!read_ref(rp, refs[k])) {
                std::printf("ERROR: cannot read the reference %s\n", rp.c_str());
                return 1;
            }
            if (!own_set)
                for (const Doc& r : refs[k]) docs[k].push_back(Doc{r.name, r.tokens, {}});
            bool same = refs[k].size() == docs[k].size();
            for (size_t i = 0; same && i < docs[k].size(); ++i)
                same = refs[k][i].name == docs[k][i].name && refs[k][i].tokens == docs[k][i].tokens;
            if (!same) {
                std::printf("ERROR: the reference %s holds other documents\n", rp.c_str());
                return 1;
            }
        }
        for (const Doc& d : docs[k]) longest = std::max(longest, d.tokens.size());
        if (!force_dir.empty()) {
            const std::string fp = (std::filesystem::path(force_dir) / (sets[k] + ".experts")).string();
            if (!read_experts(fp, docs[k], forced[k])) {
                std::printf("ERROR: cannot read the experts %s (or they belong to other documents)\n", fp.c_str());
                return 1;
            }
        }
    }

    if (!fakeq.empty()) {   // the audit's emulated int8 parts (engine NIBBLER_GATE_FAKEQ): stage 1 otherwise
#ifdef _MSC_VER
        _putenv_s("NIBBLER_GATE_FAKEQ", fakeq.c_str());
#else
        setenv("NIBBLER_GATE_FAKEQ", fakeq.c_str(), 1);
#endif
        stage = 0;
    }
    if (null_cand) {
#ifdef _MSC_VER
        _putenv_s("NIBBLER_GATE_NULL", null_sel.c_str());
#else
        setenv("NIBBLER_GATE_NULL", null_sel.c_str(), 1);
#endif
        stage = 0;
    }
    engine::CoreOptions o;
    o.slots = 1;
    o.max_context = static_cast<int>((longest + 255) / 256 * 256);
    o.kv_gib = 0.5;
    o.drafter = false;
    o.verbose = false;
    o.score = true;
    o.stage2 = stage;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t0 = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    const double t_open = std::chrono::duration<double>(Clock::now() - t0).count();
    const std::string form = engine::stage_name(core->stage2()) + (null_cand ? " + one ulp (null candidate " + null_sel + ")" : "") +
                             (fakeq.empty() ? "" : " + int8 values of " + fakeq + " (emulated)") +
                             (force_dir.empty() ? "" : ", forced routing");
    std::printf("gate_run: %s%s; engine ready in %.2f s\n", form.c_str(), ref_dir.empty() ? "" : ", with the reference's ids", t_open);
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    for (size_t k = 0; k < sets.size(); ++k) {
        std::vector<Doc>& ds = docs[k];
        const std::vector<Doc>& ref = refs[k];
        size_t positions = 0;
        for (const Doc& d : ds) positions += d.tokens.size();
        const auto t1 = Clock::now();
        for (size_t i = 0; i < ds.size(); ++i) {
            Doc& d = ds[i];
            const std::span<const int32_t> g = ref.empty() ? std::span<const int32_t>() : std::span<const int32_t>(ref[i].r.top_id);
            const std::span<const uint8_t> fe = forced[k].empty() ? std::span<const uint8_t>() : std::span<const uint8_t>(forced[k][i]);
            if (!core->reset(0, &err) || !core->score(0, d.tokens, g, fe, &d.r, &err)) {
                std::printf("ERROR: %s: %s\n", d.name.c_str(), err.c_str());
                return 1;
            }
        }
        const double t_score = std::chrono::duration<double>(Clock::now() - t1).count();
        std::string meta = std::format("{{\"form\": \"{}\", \"set\": \"{}\", \"positions\": {}, \"seconds\": {:.2f}}}", form,
                                       sets[k], positions, t_score);
        std::string outb = "NBGATE01";
        put_u32(outb, K), put_u32(outb, static_cast<uint32_t>(ds.size())), put_u32(outb, ref.empty() ? 0u : 1u);
        put_u32(outb, static_cast<uint32_t>(meta.size()));
        outb += meta;
        for (const Doc& d : ds) {
            put_u32(outb, static_cast<uint32_t>(d.name.size()));
            outb += d.name;
            put_u32(outb, static_cast<uint32_t>(d.tokens.size()));
            put(outb, d.tokens.data(), d.tokens.size());
        }
        for (const Doc& d : ds) {
            put(outb, d.r.top_id.data(), d.r.top_id.size());
            put(outb, d.r.top_lp.data(), d.r.top_lp.size());
            put(outb, d.r.rest.data(), d.r.rest.size());
            put(outb, d.r.next_lp.data(), d.r.next_lp.size());
            if (!ref.empty()) {
                put(outb, d.r.gather_lp.data(), d.r.gather_lp.size());
                put(outb, d.r.gather_rest.data(), d.r.gather_rest.size());
            }
        }
        const std::string path = (out_dir / (sets[k] + ".bin")).string();
        std::ofstream f(path, std::ios::binary);
        f.write(outb.data(), static_cast<std::streamsize>(outb.size()));
        if (!f) {
            std::printf("ERROR: cannot write %s\n", path.c_str());
            return 1;
        }
        std::string eb;   // <set>.experts: u32 docs, per document u32 n, u8 experts[n][40][8] (rank order)
        put_u32(eb, static_cast<uint32_t>(ds.size()));
        for (const Doc& d : ds) put_u32(eb, static_cast<uint32_t>(d.tokens.size())), put(eb, d.r.experts.data(), d.r.experts.size());
        std::ofstream fe((out_dir / (sets[k] + ".experts")).string(), std::ios::binary);
        fe.write(eb.data(), static_cast<std::streamsize>(eb.size()));
        if (!fe) {
            std::printf("ERROR: cannot write the experts of %s\n", sets[k].c_str());
            return 1;
        }
        std::printf("%-6s %2zu documents, %6zu positions in %5.2f s (%4.0f positions/s) -> %s (%.1f MB)\n", sets[k].c_str(),
                    ds.size(), positions, t_score, positions / t_score, path.c_str(), outb.size() / 1e6);
        ds.clear();   // the rows of a set are not needed any more
    }
    std::printf("RESULT PASS\n");
    return 0;
}
