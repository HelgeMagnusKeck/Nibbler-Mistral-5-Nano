// corpus_test.cpp - nano_corpus_test (lever 75): the copy corpus of src/nano/copy_corpus.h on the CPU. Checks its sizes,
// pieces (a match never across a piece's start, a proposal never past its end), the minimum match, ties to the newest,
// the halves taking turns (the oldest text dropped), a piece larger than a half, and pick_copy with the corpus as a
// source. Then replays written answers against the engine's lookup rule (engine.cpp copy_propose, copy rounds only, a
// window of 31 drafts, no MTP) with and without the corpus: a retry, a file written again with a change by a request
// whose prompt never held it, and a control (a new file while the corpus holds the rest of the repository) at several
// minimum match lengths. Then times the lookup and the adds on a corpus filled with the repository's sources.
// Run: build\<name>\bin\nano_corpus_test.exe [--model-dir dir] [--repo dir] [--mib 64] [--checks-only]
//      (no GPU; NIBBLER_MODEL_DIR is the default model folder, the tokenizer only; --repo: the repository's root)
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "src/nano/copy_corpus.h"
#include "src/nano/copy_index.h"
#include "src/nano/copy_views.h"
#include "src/text/tokenizer.h"

namespace {

using fp4::nano::CopyCorpus;
using fp4::nano::CopyIndex;
using Clock = std::chrono::steady_clock;

int failures = 0;
long long checks = 0;

void expect(bool ok, const char* what, double a = 0, double b = 0) {
    ++checks;
    if (ok) return;
    if (++failures <= 30) std::printf("FAIL %s (%g / %g)\n", what, a, b);
}

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

std::string read_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string s;
    for (char c : ss.str())
        if (c != '\r') s += c;
    return s;
}

std::vector<int32_t> enc(const fp4::text::Tokenizer& tok, const std::string& s) {
    std::vector<int32_t> v;
    tok.encode_with_special(s, v);
    return v;
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size())) s.replace(p, from.size(), to);
    return s;
}

// ids 10000 + k: a run of distinct tokens
std::vector<int32_t> run_of(int first, int n) {
    std::vector<int32_t> v;
    for (int k = 0; k < n; ++k) v.push_back(first + k);
    return v;
}
CopyIndex text_of(std::span<const int32_t> ids) {
    CopyIndex t;
    for (const int32_t x : ids) t.push(x);
    return t;
}
std::vector<int32_t> cat(std::vector<int32_t> a, std::span<const int32_t> b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// ------------------------------------------------------------------------------------------------ checks

void check_corpus() {
    // sizes: the largest power of two of index entries whose two halves fit (about 40 bytes a token)
    for (const int mib : {1, 16, 64}) {
        const CopyCorpus c(int64_t{mib} << 20);
        std::printf("  %3d MiB: %9zu tokens at most, %6.2f MiB held\n", mib, c.capacity(), c.bytes() / 1048576.0);
        const size_t N = static_cast<size_t>(mib) << 20;
        expect(c.bytes() <= N && c.bytes() * 2 + 64 > N, "corpus memory within its MiB, at least half of it", static_cast<double>(c.bytes()), mib);
    }
    const CopyCorpus tiny(1);
    expect(tiny.capacity() == 2 * (4096 / 2 - 1), "the smallest corpus", static_cast<double>(tiny.capacity()));

    CopyCorpus c(int64_t{1} << 20);
    const std::vector<int32_t> prompt = run_of(10000, 20), reply = run_of(20000, 40);
    c.add(cat(prompt, reply));
    // a text ending with the prompt's last 14 tokens: matched 14 back, the reply proposed up to the piece's end
    const std::vector<int32_t> t1 = cat(run_of(30000, 5), std::span(prompt).last(14));
    CopyCorpus::Match m = c.find_end_of(text_of(t1));
    int32_t out[64] = {};
    int n = c.propose(m, 64, out);
    expect(m.m.length == 14 && n == 40 && out[0] == 20000 && out[39] == 20039, "a retry's prompt end proposes the reply to its end", m.m.length, n);
    n = c.propose(m, 8, out);
    expect(n == 8 && out[7] == 20007, "a proposal of k tokens", n);
    // shorter than the minimum: nothing (an 11-token match), unless the caller asks for less
    const std::vector<int32_t> t2 = cat(run_of(30000, 5), std::span(prompt).last(CopyCorpus::kMinMatch - 1));
    expect(c.find_end_of(text_of(t2)).m.length == 0, "a match under kMinMatch is none");
    expect(c.find_end_of(text_of(t2), 3).m.length == CopyCorpus::kMinMatch - 1, "a lower minimum finds it");
    // inside the reply: the rest of the reply
    const std::vector<int32_t> t3 = cat(run_of(30000, 5), std::span(reply).first(30));
    m = c.find_end_of(text_of(t3));
    n = c.propose(m, 64, out);
    expect(m.m.length == 30 && n == 10 && out[0] == 20030, "inside the reply: its rest", m.m.length, n);
    // never across a piece's start: a second piece after the first, a text running from the first's end into the second
    const std::vector<int32_t> second = run_of(40000, 30);
    c.add(second);
    const std::vector<int32_t> t4 = cat(std::vector<int32_t>(reply.end() - 10, reply.end()), std::span(second).first(13));
    m = c.find_end_of(text_of(t4));
    expect(m.m.length == 13, "a match stops at its piece's start", m.m.length);
    // the same piece twice: the newer place on a tie
    CopyCorpus d(int64_t{1} << 20);
    d.add(cat(prompt, reply));
    d.add(run_of(50000, 100));
    d.add(cat(prompt, reply));
    m = d.find_end_of(text_of(t1));
    expect(m.m.length == 14 && m.m.end > 160, "a tie goes to the newer piece", m.m.end);
    // a longer match in an older piece beats a shorter one in a newer piece
    CopyCorpus e(int64_t{1} << 20);
    e.add(cat(prompt, reply));
    std::vector<int32_t> shorter = cat(run_of(60000, 3), std::span(prompt).last(13));
    shorter.push_back(60500);
    e.add(shorter);
    m = e.find_end_of(text_of(cat(run_of(30000, 5), std::span(prompt))));
    n = e.propose(m, 4, out);
    expect(m.m.length == 20 && out[0] == 20000, "the longer older match", m.m.length, out[0]);

    // the halves take turns: once the older half was emptied twice the first piece is gone, the newest is there
    CopyCorpus f(1);   // 2 x 2,047 tokens
    f.add(cat(prompt, reply));
    for (int k = 0; f.turns() < 2; ++k) f.add(run_of(100000 + 1000 * k, 900));
    expect(f.find_end_of(text_of(t1)).m.length == 0, "the oldest text dropped", f.find_end_of(text_of(t1)).m.length);
    expect(f.tokens() <= f.capacity(), "within its capacity", static_cast<double>(f.tokens()));
    f.add(cat(prompt, reply));
    expect(f.find_end_of(text_of(t1)).m.length == 14, "the newest text found");
    // a piece larger than a half keeps its tail
    const std::vector<int32_t> big = run_of(200000, 5000);
    f.add(big);
    expect(f.find_end_of(text_of(std::span(big).last(20))).m.length == 20, "a large piece's tail kept");
    expect(f.find_end_of(text_of(std::span(big).first(20))).m.length == 0, "a large piece's start dropped");

    // pick_copy: the corpus is one more source, from kMinMatch on; the slot's own text first on a tie
    std::array<CopyIndex, fp4::nano::kViewKinds> vs;
    int form = 0;
    CopyIndex own = text_of(cat(run_of(30000, 5), prompt));   // no repeat of its own
    fp4::nano::CopyPick pk = fp4::nano::pick_copy(own, vs, form, &c);
    expect(pk.source == fp4::nano::kCorpusSource && pk.match.length == 20 && pk.half >= 0, "the corpus as a source", pk.source, pk.match.length);
    pk = fp4::nano::pick_copy(own, vs, form, nullptr);
    expect(pk.source == -1, "no corpus, no proposal", pk.source);
    // the own text repeats the same 14 tokens: a tie with the corpus (14 there too, the text before differs)
    CopyIndex tie = text_of(cat(cat(std::vector<int32_t>(prompt.end() - 14, prompt.end()), run_of(70000, 4)), std::span(prompt).last(14)));
    CopyCorpus g(int64_t{1} << 20);
    g.add(cat(cat(run_of(80000, 3), std::span(prompt).last(14)), reply));
    form = 0;
    pk = fp4::nano::pick_copy(tie, vs, form, &g);
    expect(pk.source == 0 && pk.match.length == 14, "a tie goes to the slot's text", pk.source, pk.match.length);
    form = fp4::nano::kCorpusSource;
    pk = fp4::nano::pick_copy(tie, vs, form, &g);
    expect(pk.source == fp4::nano::kCorpusSource, "a tie goes to the form", pk.source);
}

// ------------------------------------------------------------------------------------------------ replays

struct Replay {
    int rounds = 0, kept = 0, from_corpus = 0, lost = 0;   // lost: rounds the corpus displaced a longer-keeping own proposal
    int corpus_rounds = 0, corpus_hits = 0;                // rounds with a corpus proposal, of them with its first draft right
};

// Copy rounds as the engine runs them without MTP (nano_views_test's rule): the slot's text (prompt, then what was
// written), pick_copy's source proposes up to kDrafts drafts (none under 2), the drafts kept while they equal the
// answer, then the model's own token.
constexpr int kDrafts = 31;
int kept_of(const int32_t* buf, int n, const std::vector<int32_t>& answer, size_t p) {
    int k = 0;
    while (k < n && p + k < answer.size() && buf[k] == answer[p + k]) ++k;
    return k;
}
Replay replay(const std::vector<int32_t>& prompt, const std::vector<int32_t>& answer, const CopyCorpus* corpus, int min_match) {
    CopyIndex text;
    text.start(prompt, [](int32_t t) { return t; });
    std::array<CopyIndex, fp4::nano::kViewKinds> vs;
    Replay r;
    int32_t buf[kDrafts], own[kDrafts];
    int form = 0, form0 = 0;
    for (size_t p = 0; p < answer.size();) {
        int n = 0;
        const fp4::nano::CopyPick pk = fp4::nano::pick_copy(text, vs, form, corpus, min_match);
        if (pk.source == 0) text.propose(pk.match, kDrafts, buf), n = kDrafts;
        else if (pk.source == fp4::nano::kCorpusSource) n = corpus->propose(CopyCorpus::Match{pk.match, pk.half}, kDrafts, buf);
        if (n < 2) n = 0;
        const int k = kept_of(buf, n, answer, p);
        if (pk.source == fp4::nano::kCorpusSource && n > 0) ++r.corpus_rounds, r.corpus_hits += k > 0;
        if (pk.source == fp4::nano::kCorpusSource) {
            r.from_corpus += k;
            const fp4::nano::CopyPick po = fp4::nano::pick_copy(text, vs, form0);   // what the slot alone would have proposed
            int no = 0;
            if (po.source == 0) text.propose(po.match, kDrafts, own), no = kDrafts;
            if (no >= 2 && kept_of(own, no, answer, p) > k) ++r.lost;
        }
        const size_t w = std::min<size_t>(static_cast<size_t>(k) + 1, answer.size() - p);
        for (size_t q = 0; q < w; ++q) text.push(answer[p + q]);
        p += w;
        ++r.rounds;
        r.kept += k;
    }
    return r;
}

// A request's piece as engine.cpp finish() adds it: its prompt's new tail (a cold read: all of it, at most kPromptMax,
// at least kMaxMatch) and its reply.
void add_request(CopyCorpus& c, const std::vector<int32_t>& prompt, const std::vector<int32_t>& reply) {
    const size_t take = std::min(prompt.size(), static_cast<size_t>(CopyCorpus::kPromptMax));
    std::vector<int32_t> piece(prompt.end() - static_cast<ptrdiff_t>(take), prompt.end());
    piece.insert(piece.end(), reply.begin(), reply.end());
    c.add(piece);
}

std::vector<std::filesystem::path> sources(const std::string& repo) {
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(std::filesystem::path(repo) / "src", ec);
         it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        const std::string ext = it->path().extension().string();
        if (it->is_regular_file() && (ext == ".cpp" || ext == ".h" || ext == ".cu" || ext == ".cuh") && it->file_size() < 200000)
            files.push_back(it->path());
    }
    std::sort(files.begin(), files.end());
    return files;
}

void replays(const fp4::text::Tokenizer& tok, const std::string& repo, int mib) {
    const std::string head = "<s>[SYSTEM_PROMPT]You are a coding agent.[/SYSTEM_PROMPT][INST]";
    const auto ask = [&](const std::string& what) { return enc(tok, head + what + "[/INST]"); };
    const auto reply_of = [&](const std::string& code) { return enc(tok, "Here it is:\n\n```cpp\n" + code + "\n```</s>"); };
    const std::string file = read_text(std::filesystem::path(repo) / "src/nano/slot_pick.h");
    const std::vector<int32_t> p1 = ask("Write src/nano/slot_pick.h: the slot choice of the conversation cache."), r1 = reply_of(file);
    std::printf("replays (copy rounds only, %d drafts a window; rounds without -> with the corpus):\n", kDrafts);
    {   // a retry: the same request again after the first
        CopyCorpus c(int64_t{mib} << 20);
        const Replay a = replay(p1, r1, &c, CopyCorpus::kMinMatch);
        add_request(c, p1, r1);
        const Replay b = replay(p1, r1, &c, CopyCorpus::kMinMatch);
        std::printf("  %-44s %5zu tokens: %4d -> %4d rounds, %5.2f -> %6.2f tokens a round, %d from the corpus\n", "a retry", r1.size(),
                    a.rounds, b.rounds, static_cast<double>(r1.size()) / a.rounds, static_cast<double>(r1.size()) / b.rounds, b.from_corpus);
        expect(b.rounds * 10 <= a.rounds && b.from_corpus * 10 >= static_cast<int>(r1.size()) * 9, "a retry copies its first", a.rounds, b.rounds);
    }
    {   // the file again with a change, asked by a request whose prompt never held it
        CopyCorpus c(int64_t{mib} << 20);
        add_request(c, p1, r1);
        const std::vector<int32_t> p2 = ask("In src/nano/slot_pick.h rename `slot` to `seat` everywhere and give me the whole file."),
                                   r2 = reply_of(replace_all(file, "slot", "seat"));
        const Replay a = replay(p2, r2, nullptr, 0), b = replay(p2, r2, &c, CopyCorpus::kMinMatch);
        std::printf("  %-44s %5zu tokens: %4d -> %4d rounds, %5.2f -> %6.2f tokens a round, %d from the corpus\n", "the file again, renamed (another request)",
                    r2.size(), a.rounds, b.rounds, static_cast<double>(r2.size()) / a.rounds, static_cast<double>(r2.size()) / b.rounds, b.from_corpus);
        expect(b.rounds * 2 <= a.rounds, "a file written again copies the earlier reply", a.rounds, b.rounds);
    }
    {   // control: a new file while the corpus holds the repository's other sources as earlier replies
        CopyCorpus c(int64_t{mib} << 20);
        const std::vector<std::filesystem::path> files = sources(repo);
        const std::filesystem::path target = std::filesystem::path(repo) / "src/nano/copy_views.h";
        size_t pieces = 0;
        for (const auto& f : files) {
            std::error_code ec;
            if (std::filesystem::equivalent(f, target, ec)) continue;
            add_request(c, ask("Write " + f.filename().string() + "."), reply_of(read_text(f)));
            ++pieces;
        }
        const std::vector<int32_t> p3 = ask("Write src/nano/copy_views.h: the copy drafts' views of the prompt."), r3 = reply_of(read_text(target));
        const Replay a = replay(p3, r3, nullptr, 0);
        std::printf("  control: a new file (%zu tokens) beside %zu earlier replies (%zu tokens in the corpus, %lld turns): without %d rounds (%.2f a round)\n",
                    r3.size(), pieces, c.tokens(), static_cast<long long>(c.turns()), a.rounds, static_cast<double>(r3.size()) / a.rounds);
        for (const int mm : {3, 6, 8, 12, 16, 24}) {
            const Replay b = replay(p3, r3, &c, mm);
            std::printf("    corpus matches from %2d tokens: %4d rounds (%+d), %4d drafts kept from the corpus in %4d proposals (first draft right in %4d), "
                        "%3d rounds where it displaced a longer own copy%s\n",
                        mm, b.rounds, b.rounds - a.rounds, b.from_corpus, b.corpus_rounds, b.corpus_hits, b.lost,
                        mm == CopyCorpus::kMinMatch ? "  <- kMinMatch" : "");
            if (mm == CopyCorpus::kMinMatch) expect(b.rounds <= a.rounds, "the control loses no rounds at kMinMatch", a.rounds, b.rounds);
        }
    }
}

// ------------------------------------------------------------------------------------------------ timing

void timing(const fp4::text::Tokenizer& tok, const std::string& repo, int mib) {
    const std::vector<std::filesystem::path> files = sources(repo);
    std::vector<std::vector<int32_t>> pieces;
    size_t total = 0;
    for (const auto& f : files) {
        pieces.push_back(enc(tok, "Write " + f.filename().string() + ".[/INST]```cpp\n" + read_text(f) + "\n```</s>"));
        total += pieces.back().size();
    }
    CopyCorpus c(int64_t{mib} << 20);
    Clock::time_point t0 = Clock::now();
    double worst_add = 0;
    size_t added = 0;
    for (int pass = 0; added < c.capacity() * 3 / 2 && pass < 64; ++pass)   // full: the halves have turned
        for (const auto& p : pieces) {
            const Clock::time_point a = Clock::now();
            c.add(p);
            worst_add = std::max(worst_add, ms_since(a));
            added += p.size();
        }
    const double fill = ms_since(t0);
    std::printf("timing (%d MiB, %zu tokens of %zu files a pass; best of 3):\n", mib, total, files.size());
    std::printf("  filled with %zu tokens in %.1f ms (%.1f ns a token, the slowest add %.3f ms); it holds %zu, %lld turns, %.1f MiB\n", added, fill,
                fill * 1e6 / static_cast<double>(added), worst_add, c.tokens(), static_cast<long long>(c.turns()), c.bytes() / 1048576.0);
    // a reply of 2,048 and one of 2,048 + kPromptMax tokens added
    std::vector<int32_t> big;
    for (const auto& p : pieces) {
        big.insert(big.end(), p.begin(), p.end());
        if (big.size() >= 2048 + CopyCorpus::kPromptMax) break;
    }
    big.resize(std::min<size_t>(big.size(), 2048 + CopyCorpus::kPromptMax));
    double add_small = 1e30, add_big = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        t0 = Clock::now();
        c.add(std::span(big).first(2048));
        add_small = std::min(add_small, ms_since(t0));
        t0 = Clock::now();
        c.add(big);
        add_big = std::min(add_big, ms_since(t0));
    }
    std::printf("  an add of 2,048 tokens %.3f ms, of %zu tokens %.3f ms\n", add_small, big.size(), add_big);
    // lookups while a slot writes: a file the corpus holds (long matches), and text it does not (a new mix of lines)
    const std::vector<int32_t>& known = pieces.back();   // the newest piece: in the corpus however small it is
    std::vector<int32_t> fresh = enc(tok, "[INST]Write something new.[/INST]");
    for (size_t k = 0; k < 4000; ++k) fresh.push_back(1000 + static_cast<int32_t>((k * 7919u) % 120000u));
    std::array<CopyIndex, fp4::nano::kViewKinds> vs;
    for (int which = 0; which < 2; ++which) {
        const std::vector<int32_t>& w = which == 0 ? known : fresh;
        double best_c = 1e30, best_p = 1e30, best_p0 = 1e30;
        int found = 0, n = 0;
        for (int rep = 0; rep < 3; ++rep) {
            CopyIndex text;
            const size_t step = std::max<size_t>(1, w.size() / 2000);
            double tc = 0, tp = 0, tp0 = 0;
            found = n = 0;
            for (size_t p = 0; p < w.size(); ++p) {
                text.push(w[p]);
                if (p % step) continue;
                ++n;
                Clock::time_point a = Clock::now();
                const CopyCorpus::Match m = c.find_end_of(text);
                tc += ms_since(a);
                found += m.m.length > 0;
                int form = 0;
                a = Clock::now();
                (void)fp4::nano::pick_copy(text, vs, form, &c);
                tp += ms_since(a);
                a = Clock::now();
                (void)fp4::nano::pick_copy(text, vs, form);
                tp0 += ms_since(a);
            }
            best_c = std::min(best_c, tc / n), best_p = std::min(best_p, tp / n), best_p0 = std::min(best_p0, tp0 / n);
        }
        std::printf("  a lookup while writing %s: corpus %.2f us (%d of %d found), pick_copy %.2f us with it, %.2f us without\n",
                    which == 0 ? "a file the corpus holds    " : "text the corpus does not hold", best_c * 1e3, found, n, best_p * 1e3, best_p0 * 1e3);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* env = std::getenv("NIBBLER_MODEL_DIR");
    std::string model_dir = env && *env ? env : "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview", repo = ".";
    int mib = 64;
    bool checks_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--repo" && i + 1 < argc) repo = argv[++i];
        else if (a == "--mib" && i + 1 < argc) mib = std::max(1, std::atoi(argv[++i]));
        else if (a == "--checks-only") checks_only = true;
        else return std::printf("usage: nano_corpus_test [--model-dir dir] [--repo dir] [--mib 64] [--checks-only]\n"), 1;
    }
    std::printf("corpus sizes:\n");
    check_corpus();
    std::printf("corpus and pick_copy: %lld checks, %d failed\n", checks, failures);
    fp4::text::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) return std::printf("FAIL tokenizer: %s\n", err.c_str()), 1;
    if (read_text(std::filesystem::path(repo) / "src/nano/slot_pick.h").size() < 1000)
        return std::printf("FAIL cannot read src/nano/slot_pick.h (--repo: the repository's root)\n"), 1;
    replays(tok, repo, mib);
    if (!checks_only) timing(tok, repo, mib);
    std::printf("%s: %lld checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
