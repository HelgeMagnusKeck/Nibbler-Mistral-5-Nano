// Speed on one thread: encoding mixed text, code and prose, split into its stages (UTF-8 check, pre-split scanner,
// everything), decoding, and the UTF-8 stream. Target: 10 MB/s or more for encode on mixed code and prose.
#include <filesystem>
#include <thread>

#include "src/text/split.h"
#include "src/text/utf8.h"
#include "tests/text/check.h"
#include "tests/text/mini_json.h"

namespace fp4::text::test {

namespace {

// Best of `reps` runs of f, in seconds.
template <class F>
double best_of(int reps, F&& f) {
    double best = 1e9;
    for (int i = 0; i < reps; ++i) {
        const double t0 = now_s();
        f();
        best = std::min(best, now_s() - t0);
    }
    return best;
}

std::string files_under(const std::string& root, std::initializer_list<const char*> suffixes, std::size_t budget) {
    std::string all, one;
    std::error_code ec;
    std::vector<std::filesystem::path> paths;
    for (const auto& e : std::filesystem::recursive_directory_iterator(root, ec)) {
        if (!e.is_regular_file()) continue;
        for (const char* s : suffixes)
            if (e.path().extension() == s) paths.push_back(e.path());
    }
    std::sort(paths.begin(), paths.end());
    for (const auto& p : paths) {
        if (p.filename() == "unicode_tables.inc" || !read_all(p.string(), one)) continue;
        if (all.size() + one.size() > budget) continue;
        all += one;
    }
    return all;
}

void measure(const Tokenizer& tok, const char* name, const std::string& text) {
    if (text.empty()) return;
    const double mb = static_cast<double>(text.size()) / 1e6;
    const auto* s = reinterpret_cast<const std::uint8_t*>(text.data());
    const int reps = text.size() > (4u << 20) ? 3 : 7;
    std::size_t pieces = 0;
    const double t_valid = best_of(reps, [&] { expect(utf8_valid(text), "speed corpus %s is not UTF-8", name); });
    const double t_split = best_of(reps, [&] {
        pieces = 0;
        detail::Splitter sp;
        for (std::size_t p = 0; p < text.size(); ++pieces) p = sp.next(s, p, text.size());
    });
    std::vector<TokenId> ids;
    ids.reserve(text.size());
    const double t_encode = best_of(reps, [&] {
        ids.clear();
        tok.encode(text, ids);
    });
    std::string back;
    back.reserve(text.size());
    const double t_decode = best_of(reps, [&] {
        back.clear();
        tok.decode(ids, back);
    });
    expect(back == text, "speed corpus %s: round trip", name);
    std::printf("  speed %-34s %6.2f MB %7zu tokens: encode %6.1f MB/s (%5.2f M tokens/s); of its time: UTF-8 check %4.1f%%, "
                "pre-split %4.1f%% (%zu pieces, %.1f bytes each), merging and lookups %4.1f%%; decode %6.0f MB/s\n",
                name, mb, ids.size(), mb / t_encode, static_cast<double>(ids.size()) / t_encode / 1e6,
                100 * t_valid / t_encode, 100 * t_split / t_encode, pieces, static_cast<double>(text.size()) / pieces,
                100 * (t_encode - t_valid - t_split) / t_encode, mb / t_decode);
}

}  // namespace

void test_speed(const Tokenizer& tok, const std::string& repo, const std::string& dir) {
    (void)dir;
    const Pin pin;
    const MachineLoad load;
    std::printf("speed: one thread, %s\n", pin.what.c_str());
    std::string file;
    Json big;
    std::string mixed;
    if (read_all(repo + "/tests/golden/basalt/tokenize_200kb.json", file) && JsonParser(file).parse(big) && big.get("text"))
        for (int i = 0; i < 10; ++i) mixed += big.get("text")->str;
    std::string code;
    for (const char* top : {"/src", "/tests", "/tools", "/lab", "/probe"})
        code += files_under(repo + top, {".cpp", ".h", ".cu", ".cuh", ".py", ".ps1"}, 1u << 20);
    std::string prose = files_under(repo + "/docs", {".md"}, 3u << 20);
    // other components' files may hold anything; the corpora are made valid UTF-8 first
    for (std::string* c : {&mixed, &code, &prose}) {
        std::string clean;
        utf8_sanitize(*c, clean);
        *c = std::move(clean);
    }
    const std::string all = mixed + code + prose;

    measure(tok, "Basalt's 200 KB mix (x10: repeats)", mixed);
    measure(tok, "this repo's code (C++, CUDA, Python)", code);
    measure(tok, "this repo's documents (Markdown)", prose);
    measure(tok, "all of the above", all);

    // a thread's first encode starts with an empty word cache
    double cold = 0;
    std::thread fresh([&] {
        const Pin p2;
        std::vector<TokenId> v;
        v.reserve(all.size());
        const double t0 = now_s();
        tok.encode(all, v);
        cold = now_s() - t0;
    });
    fresh.join();
    std::printf("  speed all of the above in a new thread (empty word cache): %.1f MB/s\n",
                static_cast<double>(all.size()) / 1e6 / cold);

    // the UTF-8 stream as the server uses it: one token at a time
    std::vector<TokenId> ids;
    tok.encode(all, ids);
    std::string out;
    out.reserve(all.size());
    const double t = best_of(3, [&] {
        out.clear();
        Utf8Stream st(tok);
        for (const TokenId id : ids) st.push(id, out);
        st.finish(out);
    });
    expect(out == all, "stream of the speed corpus differs");
    std::printf("  speed Utf8Stream: %.1f ns per token (%zu tokens)\n", t / static_cast<double>(ids.size()) * 1e9, ids.size());

    // the target: 10 MB/s on mixed code and prose, with the word cache as warm as a server thread's
    std::vector<TokenId> v;
    v.reserve(all.size());
    const double te = best_of(3, [&] {
        v.clear();
        tok.encode(all, v);
    });
    const double rate = static_cast<double>(all.size()) / 1e6 / te;
    const double busy = load.busy();
    expect(rate >= 10.0, "encode speed %.1f MB/s is below the target of 10 MB/s (machine %.0f%% busy)", rate, busy * 100);
    std::printf("speed: encode %.1f MB/s on %.1f MB of mixed code and prose (target 10 MB/s); the machine's cores were "
                "%.0f%% busy meanwhile\n",
                rate, static_cast<double>(all.size()) / 1e6, busy * 100);
}

}  // namespace fp4::text::test
