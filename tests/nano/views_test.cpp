// views_test.cpp - nano_views_test (levers 83-85): the copy views of src/nano/copy_views.h on the CPU. Checks the text
// forms (read tools' line numbers taken off, JSON string escapes, patch line prefixes), which prompt pieces get views,
// the cap, and the views' own lookup (CopyIndex::find_end_of / propose_piece). Then replays written answers against the
// engine's lookup rule (engine.cpp copy_propose: the views' match when it reaches further back than the slot's text)
// with and without the views: an agent's write and edit calls whose JSON arguments carry a file the prompt showed
// with cat -n numbers or as is, a cat -n rewrite, apply_patch and ```diff answers, and a plain rewrite whose views must
// not cost drafts. Copy rounds only (no MTP, a fixed window of 31 drafts): tokens per round of copying, the upper bound
// the engine's policy chooses under. Then times the views' making at 2K-128K prompt tokens.
// Run: build\<name>\bin\nano_views_test.exe [--model-dir dir] [--repo dir] [--file src/nano/slot_pick.h] [--checks-only]
//      (no GPU; NIBBLER_MODEL_DIR is the default model folder, the tokenizer only; --repo: the repository's root)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "src/nano/copy_index.h"
#include "src/nano/copy_views.h"
#include "src/text/tokenizer.h"

namespace {

using fp4::nano::CopyIndex;
namespace views = fp4::nano::views;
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

std::string numbered(const std::string& f, const char* fmt) {   // the file as a read tool shows it
    std::string out;
    int i = 0;
    for (size_t pos = 0; pos <= f.size();) {
        size_t nl = f.find('\n', pos);
        if (nl == std::string::npos) nl = f.size();
        char num[32];
        std::snprintf(num, sizeof num, fmt, ++i);
        out += num;
        out.append(f, pos, nl - pos);
        out += '\n';
        pos = nl + 1;
    }
    return out;
}

std::string esc(std::string_view t) {
    std::string o;
    views::json_escape(t, o);
    return o;
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size())) s.replace(p, from.size(), to);
    return s;
}

// ------------------------------------------------------------------------------------------------ text forms

void check_forms() {
    const auto pre = [](std::string_view line) { return views::number_prefix(line); };
    expect(pre("     1\tint x;\n").sep == 1 && pre("     1\tint x;\n").length == 7, "cat -n prefix");
    expect(pre("    12\xE2\x86\x92int x;").sep == 2 && pre("    12\xE2\x86\x92int x;").length == 9, "arrow prefix");
    expect(pre("7: int x;").sep == 3 && pre("7: int x;").length == 3 && pre("7: int x;").number == 7, "colon prefix");
    expect(pre("   3 | int x;").sep == 4 && pre("   3 | int x;").length == 7, "bar prefix");
    expect(pre("00042| int x;").sep == 4 && pre("00042| int x;").number == 42, "zero-padded bar prefix");
    expect(pre("int x = 1;").sep == 0 && pre("1234567890\tx").sep == 0 && pre("12 x").sep == 0, "no prefix");

    std::string s;
    expect(views::strip_numbers("     1\ta\n     2\t  b\n     3\t\n", s) && s == "a\n  b\n\n", "cat -n run stripped");
    expect(views::strip_numbers("head\n1: x\n2: y\ntail", s) && s == "head\nx\ny\ntail", "colon run among other lines");
    expect(!views::strip_numbers("12: x\n57: y\n", s), "scattered numbers (grep -n) are no run");
    expect(!views::strip_numbers("     1\tonly one line\n", s), "a single numbered line is no run");
    expect(views::strip_numbers("     1\ta\n2: b\n3: c\n", s) && s == "     1\ta\nb\nc\n", "another separator starts a new run");
    expect(views::strip_numbers("     1\ta\r\n     2\tb\r\n", s) && s == "a\r\nb\r\n", "CRLF lines keep their ends");

    expect(esc("a \"q\" \\ \n\t\r\x01/\xC3\xA9") == "a \\\"q\\\" \\\\ \\n\\t\\r\\u0001/\xC3\xA9", "JSON escapes");
    std::string p;
    views::prefix_lines("a\n b\n\nc", '-', p);
    expect(p == "-a\n- b\n-\n-c", "patch line prefixes");
    expect(views::diff_hint("tools: apply_patch") && views::diff_hint("x\n@@ -1,3 +1,4 @@\n") && views::diff_hint("*** Begin Patch") &&
               !views::diff_hint("git diff shows changes"), "diff hint");
}

// ------------------------------------------------------------------------------------------------ pieces and lookup

std::vector<int32_t> enc(const fp4::text::Tokenizer& tok, const std::string& s) {
    std::vector<int32_t> v;
    tok.encode_with_special(s, v);
    return v;
}

// The views as separate pieces, decoded.
std::vector<std::string> pieces_of(const fp4::text::Tokenizer& tok, const std::vector<int32_t>& v) {
    std::vector<std::string> out;
    size_t a = 0;
    for (size_t i = 0; i <= v.size(); ++i)
        if (i == v.size() || v[i] == CopyIndex::kPieceEnd) {
            if (i > a) {
                out.emplace_back();
                tok.decode(std::span<const int32_t>(v.data() + a, i - a), out.back());
            }
            a = i + 1;
        }
    return out;
}

using fp4::nano::ViewTokens;

size_t count(const fp4::text::Tokenizer& tok, const ViewTokens& v) {
    size_t n = 0;
    for (const auto& k : v) n += pieces_of(tok, k).size();
    return n;
}

void check_pieces(const fp4::text::Tokenizer& tok, const std::string& file) {
    const std::string tools = "[{\"type\": \"function\", \"function\": {\"name\": \"read_file\", \"parameters\": {}}}]";
    const std::string prompt = "<s>[SYSTEM_PROMPT]You edit files.\nBe brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]" + tools +
                               "[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]Fix it.[/INST]"
                               "[TOOL_CALLS]read_file[ARGS]{\"path\": \"a.h\"}[TOOL_RESULTS]" + numbered(file, "%6d\t") + "[/TOOL_RESULTS]";
    const std::vector<int32_t> ids = enc(tok, prompt);
    ViewTokens v;
    fp4::nano::ViewStats st;
    fp4::nano::build_copy_views(tok, ids, fp4::nano::kViewsAll, 1 << 20, v, &st);
    // the system prompt (a JSON view: it has a line break) and the tool result (numbers off, then JSON); the one-line
    // user message, the tool list, the settings, the call's name and arguments get none; no diff hint
    expect(st.pieces == 2 && st.numbered == 1 && !st.diff, "pieces with views", st.pieces, st.numbered);
    const std::vector<std::string> pn = pieces_of(tok, v[0]), pj = pieces_of(tok, v[1]);
    expect(pn.size() == 1 && pj.size() == 2 && v[2].empty(), "views made by kind", static_cast<double>(pn.size()), static_cast<double>(pj.size()));
    if (pn.size() == 1 && pj.size() == 2) {
        expect(pj[0] == "You edit files.\\nBe brief.", "the system prompt as a JSON string");
        expect(pn[0] == file + "\n", "the tool result without its numbers");
        expect(pj[1] == esc(file + "\n"), "the tool result without its numbers as a JSON string");
    }
    // each view is the text tokenized as a whole
    std::vector<int32_t> want;
    tok.encode(file + "\n", want);
    want.push_back(CopyIndex::kPieceEnd);
    expect(v[0] == want, "a view's tokens are its text's own");
    // the letters pick the views
    fp4::nano::build_copy_views(tok, ids, fp4::nano::kViewNumbers, 1 << 20, v, &st);
    expect(count(tok, v) == 1 && !v[0].empty(), "numbers only");
    fp4::nano::build_copy_views(tok, ids, fp4::nano::kViewJson, 1 << 20, v, &st);
    expect(count(tok, v) == 2 && st.numbered == 0, "JSON only: the numbered text escaped as it is");
    fp4::nano::build_copy_views(tok, ids, 0, 1 << 20, v, &st);
    expect(count(tok, v) == 0, "no views");
    // the cap keeps the newest views
    fp4::nano::build_copy_views(tok, ids, fp4::nano::kViewsAll, 100, v, &st);
    expect(v[0].size() == 100 && v[0].back() == CopyIndex::kPieceEnd && v[1].size() == 100, "the cap", static_cast<double>(v[0].size()));
    // the diff hint: three more views per piece, as JSON strings with tools offered, plain without
    const std::string patch_tools = replace_all(tools, "read_file", "apply_patch");
    fp4::nano::build_copy_views(tok, enc(tok, replace_all(prompt, tools, patch_tools)), fp4::nano::kViewsAll, 1 << 20, v, &st);
    const std::vector<std::string> pd = pieces_of(tok, v[2]);
    expect(st.diff && pd.size() == 2 * 3 && count(tok, v) == 9, "diff views", static_cast<double>(pd.size()));
    if (pd.size() == 6) {
        std::string ctx, del;
        views::prefix_lines(file + "\n", ' ', ctx);
        views::prefix_lines(file + "\n", '-', del);
        expect(pd[5] == esc(ctx) && pd[4] == esc(del), "diff views as JSON strings, ' ' the newest");
    }
    const std::string chat = "<s>[INST]Make a unified diff of this:\n" + file + "[/INST]";
    fp4::nano::build_copy_views(tok, enc(tok, chat), fp4::nano::kViewsAll, 1 << 20, v, &st);
    const std::vector<std::string> pc = pieces_of(tok, v[2]);
    expect(st.diff && pc.size() == 3 && pc[2].starts_with(" Make a unified diff"), "plain diff views without tools",
           static_cast<double>(pc.size()));

    // the cache: the same views without decoding or tokenizing again, and a next turn makes only its new pieces' views;
    // a cached diff hint still counts
    fp4::nano::ViewCache cache(1 << 20);
    ViewTokens c1, c2;
    fp4::nano::build_copy_views(tok, ids, fp4::nano::kViewsAll, 1 << 20, c1, &st, &cache);
    fp4::nano::build_copy_views(tok, ids, fp4::nano::kViewsAll, 1 << 20, c2, &st, &cache);
    fp4::nano::build_copy_views(tok, ids, fp4::nano::kViewsAll, 1 << 20, v);
    expect(c1 == v && c2 == v && st.cached == 2, "cached views are the same", st.cached);
    const std::vector<int32_t> next = enc(tok, prompt + "Done.\nNext?</s>[INST]Again.[/INST]");
    fp4::nano::build_copy_views(tok, next, fp4::nano::kViewsAll, 1 << 20, c2, &st, &cache);
    fp4::nano::build_copy_views(tok, next, fp4::nano::kViewsAll, 1 << 20, v);
    expect(c2 == v && st.cached == 2 && st.pieces == 3, "a next turn: only the new piece made", st.cached, st.pieces);
    const std::vector<int32_t> pids = enc(tok, replace_all(prompt, tools, patch_tools));
    fp4::nano::build_copy_views(tok, pids, fp4::nano::kViewsAll, 1 << 20, c2, &st, &cache);
    fp4::nano::build_copy_views(tok, pids, fp4::nano::kViewsAll, 1 << 20, c2, &st, &cache);
    fp4::nano::build_copy_views(tok, pids, fp4::nano::kViewsAll, 1 << 20, v);
    expect(c2 == v && st.diff && st.cached == 2, "a cached diff hint", st.cached);

    // the views' lookup: a text ending like a view proposes the view's tokens after it, up to its piece's end
    CopyIndex vi;
    std::vector<int32_t> vt = {11000, 11001, 11002, 11003, 11004, CopyIndex::kPieceEnd, 11002, 11003, 11005, CopyIndex::kPieceEnd};
    vi.start(vt, [](int32_t t) { return t; });
    CopyIndex text;
    for (int32_t t : {12000, 11001, 11002, 11003}) text.push(t);
    CopyIndex::Match m = vi.find_end_of(text);
    int32_t out[8] = {};
    const int n = m.length >= CopyIndex::kGram ? vi.propose_piece(m, 8, out) : 0;
    expect(m.length == 3 && m.end == 3 && n == 1 && out[0] == 11004, "views' lookup stops at its piece's end", m.length, n);
    text.clear();
    for (int32_t t : {11000, 11001, 11002}) text.push(t);
    m = vi.find_end_of(text);
    expect(m.length == 3 && m.end == 2 && vi.propose_piece(m, 8, out) == 2 && out[1] == 11004, "views' lookup", m.length, m.end);
    text.clear();
    for (int32_t t : {11005, 11006, 11007}) text.push(t);
    expect(vi.find_end_of(text).length == 0, "no match");
    CopyIndex empty;
    expect(empty.find_end_of(text).length == 0, "empty views");

    // pick_copy: the longest match; a tie goes to the form, which only a contested lookup sets
    std::array<CopyIndex, fp4::nano::kViewKinds> vs;
    vs[1].start(std::vector<int32_t>{11000, 11001, 11002, 11003, 11009, CopyIndex::kPieceEnd}, [](int32_t t) { return t; });
    CopyIndex t2;
    for (int32_t t : {11000, 11001, 11002, 11003, 11004, 11000, 11001, 11002, 11003}) t2.push(t);   // both match 4
    int form = 0;
    fp4::nano::CopyPick pk = fp4::nano::pick_copy(t2, vs, form);
    expect(pk.source == 0 && pk.match.length == 4 && form == 0, "a tie goes to the text at first", pk.source, pk.match.length);
    form = 2;
    pk = fp4::nano::pick_copy(t2, vs, form);
    expect(pk.source == 2 && form == 2, "a tie goes to the form", pk.source, form);
    CopyIndex t3;
    for (int32_t t : {12001, 12002, 12003, 11000, 11001, 11002, 11003}) t3.push(t);   // the view 4, the text none
    form = 0;
    pk = fp4::nano::pick_copy(t3, vs, form);
    expect(pk.source == 2 && pk.match.length == 4 && form == 0, "a strict win alone does not set the form", pk.source, form);
    CopyIndex t4;
    for (int32_t t : {11001, 11002, 11003, 11004, 12000, 11000, 11001, 11002, 11003}) t4.push(t);   // the view 4, the text 3
    pk = fp4::nano::pick_copy(t4, vs, form);
    expect(pk.source == 2 && form == 2, "a contested win sets the form", pk.source, form);
}

// ------------------------------------------------------------------------------------------------ replays

struct Replay {
    int rounds = 0, kept = 0, from_views = 0;
    double per_round(size_t n) const { return rounds ? static_cast<double>(n) / rounds : 0; }
};

// Copy rounds as the engine runs them without MTP: the slot's text (prompt, then what was written) and the views,
// pick_copy's source proposes up to kDrafts drafts (none under 2), the drafts kept while they equal the answer, then
// the model's own token.
constexpr int kDrafts = 31;
Replay replay(const std::vector<int32_t>& prompt, const std::vector<int32_t>& answer, std::span<const CopyIndex> vs) {
    CopyIndex text;
    text.start(prompt, [](int32_t t) { return t; });
    Replay r;
    int32_t buf[kDrafts];
    int form = 0;
    for (size_t p = 0; p < answer.size();) {
        int n = 0;
        const fp4::nano::CopyPick pk = fp4::nano::pick_copy(text, vs, form);
        if (pk.source == 0) text.propose(pk.match, kDrafts, buf), n = kDrafts;
        else if (pk.source > 0) n = vs[static_cast<size_t>(pk.source - 1)].propose_piece(pk.match, kDrafts, buf);
        if (n < 2) n = 0;
        int k = 0;
        while (k < n && p + k < answer.size() && buf[k] == answer[p + k]) ++k;
        const size_t w = std::min<size_t>(static_cast<size_t>(k) + 1, answer.size() - p);
        for (size_t q = 0; q < w; ++q) text.push(answer[p + q]);
        p += w;
        ++r.rounds;
        r.kept += k;
        if (pk.source > 0) r.from_views += k;
    }
    return r;
}

struct Case {
    const char* name;
    std::string prompt, answer;
    double at_least;   // tokens per round with the views against without
};

void replays(const fp4::text::Tokenizer& tok, const std::string& file) {
    // a change an agent makes: one name renamed throughout, a function's lines changed
    std::string from = "slot", to = "seat";
    const std::string renamed = replace_all(file, from, to);
    const size_t a = file.size() / 3, b = std::min(file.size(), a + file.size() / 5);
    const size_t a0 = file.rfind('\n', a) + 1, b0 = file.find('\n', b);
    const std::string region = file.substr(a0, b0 - a0), region2 = replace_all(region, from, to);
    const std::string tools = "[{\"type\": \"function\", \"function\": {\"name\": \"read_file\", \"description\": \"Read a file.\", "
                              "\"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}}}}}, "
                              "{\"type\": \"function\", \"function\": {\"name\": \"write_file\", \"parameters\": {}}}, "
                              "{\"type\": \"function\", \"function\": {\"name\": \"edit_file\", \"parameters\": {}}}]";
    const std::string head = "<s>[SYSTEM_PROMPT]You are a coding agent. Use the tools.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]";
    const std::string settings = "[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS]";
    const auto agent = [&](const std::string& tl, const std::string& shown) {
        return head + tl + settings + "[INST]Rename " + from + " to " + to + " in a.h.[/INST][TOOL_CALLS]read_file[ARGS]{\"path\": \"a.h\"}"
               "[TOOL_RESULTS]" + shown + "[/TOOL_RESULTS]";
    };
    const std::string catn = numbered(file, "%6d\t");
    const std::string write = "[TOOL_CALLS]write_file[ARGS]{\"path\": \"a.h\", \"content\": \"" + esc(renamed + "\n") + "\"}</s>";
    const std::string edit = "[TOOL_CALLS]edit_file[ARGS]{\"path\": \"a.h\", \"old_string\": \"" + esc(region) + "\", \"new_string\": \"" +
                             esc(region2) + "\"}</s>";
    // a patch of the region: three lines of context around each changed line, as apply_patch's V4A and a unified diff
    std::string hunk;
    {
        std::vector<std::string> ls, ln;
        for (size_t p = 0; p <= region.size();) {
            size_t e = region.find('\n', p);
            if (e == std::string::npos) e = region.size();
            ls.push_back(region.substr(p, e - p));
            p = e + 1;
        }
        for (const std::string& l : ls) ln.push_back(replace_all(l, from, to));
        for (size_t i = 0; i < ls.size(); ++i) {
            if (ls[i] == ln[i]) hunk += " " + ls[i] + "\n";
            else hunk += "-" + ls[i] + "\n+" + ln[i] + "\n";
        }
    }
    const std::string patch_tools = replace_all(tools, "write_file", "apply_patch");
    const std::string patch = "[TOOL_CALLS]apply_patch[ARGS]{\"input\": \"" + esc("*** Begin Patch\n*** Update File: a.h\n@@\n" + hunk + "*** End Patch\n") + "\"}</s>";
    const std::string chat_diff = "<s>[INST]This is a.h:\n\n```cpp\n" + file + "\n```\n\nRename " + from + " to " + to +
                                  " in the lines below the middle. Answer with a unified diff.[/INST]";
    std::vector<Case> cs = {
        {"agent write, cat -n read", agent(tools, catn), write, 2.5},
        {"agent write, plain read", agent(tools, file + "\n"), write, 2.5},
        {"agent edit, cat -n read", agent(tools, catn), edit, 1.5},
        {"agent edit, plain read", agent(tools, file + "\n"), edit, 1.5},
        {"cat -n rewrite", "<s>[INST]This is a.h as the read tool shows it, with line numbers:\n\n" + catn + "\nRename " + from + " to " + to +
                               ". Reply with the whole new file in one ```cpp block, without the line numbers.[/INST]",
         "```cpp\n" + renamed + "\n```</s>", 2.0},
        {"arrow rewrite", "<s>[INST]This is a.h:\n\n" + numbered(file, "%6d\xE2\x86\x92") + "\nRename " + from + " to " + to + ".[/INST]",
         "```cpp\n" + renamed + "\n```</s>", 2.0},
        {"apply_patch, cat -n read", agent(patch_tools, catn), patch, 1.5},
        {"unified diff in chat", chat_diff, "```diff\n--- a/a.h\n+++ b/a.h\n@@ -1,1 +1,1 @@\n" + hunk + "```</s>", 1.5},
        {"plain rewrite (control)", "<s>[INST]This is a.h:\n\n```cpp\n" + file + "\n```\n\nRename " + from + " to " + to +
                                        ". Reply with the whole new file.[/INST]",
         "```cpp\n" + renamed + "\n```</s>", 1.0},
    };
    std::printf("replays (copy rounds only, %d drafts a window; tokens per round without / with the views):\n", kDrafts);
    for (const Case& c : cs) {
        const std::vector<int32_t> prompt = enc(tok, c.prompt), answer = enc(tok, c.answer);
        ViewTokens v;
        fp4::nano::ViewStats st;
        fp4::nano::build_copy_views(tok, prompt, fp4::nano::kViewsAll, 1 << 20, v, &st);
        std::array<CopyIndex, fp4::nano::kViewKinds> vs;
        for (size_t k = 0; k < vs.size(); ++k) vs[k].start(v[k], [](int32_t t) { return t; });
        const Replay r0 = replay(prompt, answer, {}), r1 = replay(prompt, answer, vs);
        const double t0 = r0.per_round(answer.size()), t1 = r1.per_round(answer.size());
        std::printf("  %-26s %5zu tokens: %5d -> %5d rounds, %5.2f -> %5.2f tokens a round (x%.2f), drafts kept %d -> %d (%d from views); "
                    "%zu view tokens%s\n",
                    c.name, answer.size(), r0.rounds, r1.rounds, t0, t1, t0 > 0 ? t1 / t0 : 0, r0.kept, r1.kept, r1.from_views, st.tokens,
                    st.diff ? ", diff" : "");
        expect(t1 >= c.at_least * t0, c.name, t1, t0);
    }
}

// ------------------------------------------------------------------------------------------------ timing

void timing(const fp4::text::Tokenizer& tok, const std::string& repo) {
    std::vector<std::filesystem::path> files;
    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(std::filesystem::path(repo) / "src", ec);
         it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        const std::string ext = it->path().extension().string();
        if (it->is_regular_file() && (ext == ".cpp" || ext == ".h")) files.push_back(it->path());
    }
    std::sort(files.begin(), files.end());
    std::printf("making the views (an agent's prompt: read_file calls, cat -n results; best of 3):\n");
    for (const size_t want : {2048u, 14336u, 65536u, 131072u}) {
        for (const bool diff : {false, true}) {
            std::string p = std::string("<s>[SYSTEM_PROMPT]You are a coding agent.\nUse the tools.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"name\": \"") +
                            (diff ? "apply_patch" : "read_file") + "\"}][/AVAILABLE_TOOLS][INST]Look at the sources.[/INST]";
            std::vector<int32_t> ids = enc(tok, p);
            size_t before = 0;   // the prompt without its last read: the turn before
            for (size_t f = 0; f < files.size() && ids.size() < want; ++f) {
                const std::string piece = "[TOOL_CALLS]read_file[ARGS]{\"path\": \"" + files[f].filename().string() + "\"}[TOOL_RESULTS]" +
                                          numbered(read_text(files[f]), "%6d\t") + "[/TOOL_RESULTS]";
                const std::vector<int32_t> more = enc(tok, piece);
                if (more.size() > want / 4) continue;   // no single file a large part of the prompt
                before = ids.size();
                ids.insert(ids.end(), more.begin(), more.end());
            }
            double best = 1e30, best_index = 1e30, best_cached = 1e30, best_next = 1e30;
            ViewTokens v, vp;
            fp4::nano::build_copy_views(tok, std::span<const int32_t>(ids.data(), before), fp4::nano::kViewsAll, 1 << 21, vp);
            fp4::nano::ViewStats st;
            for (int rep = 0; rep < 3; ++rep) {
                const Clock::time_point t0 = Clock::now();
                fp4::nano::build_copy_views(tok, ids, fp4::nano::kViewsAll, 1 << 21, v, &st);
                const double tb = ms_since(t0);
                const Clock::time_point t1 = Clock::now();
                std::array<CopyIndex, fp4::nano::kViewKinds> vs;
                for (size_t k = 0; k < vs.size(); ++k) vs[k].start(v[k], [](int32_t t) { return t; });
                best = std::min(best, tb), best_index = std::min(best_index, ms_since(t1));
                // a next turn of the same conversation: its pieces in the cache
                fp4::nano::ViewCache cache(1 << 23);
                fp4::nano::build_copy_views(tok, ids, fp4::nano::kViewsAll, 1 << 21, v, nullptr, &cache);
                const Clock::time_point t2 = Clock::now();
                fp4::nano::build_copy_views(tok, ids, fp4::nano::kViewsAll, 1 << 21, v, nullptr, &cache);
                best_cached = std::min(best_cached, ms_since(t2));
                // the slot's indices of the turn before take the next turn's views (lever 88's start)
                for (size_t k = 0; k < vs.size(); ++k) vs[k].start(vp[k], [](int32_t t) { return t; });
                const Clock::time_point t3 = Clock::now();
                for (size_t k = 0; k < vs.size(); ++k) vs[k].start(v[k], [](int32_t t) { return t; });
                best_next = std::min(best_next, ms_since(t3));
            }
            std::printf("  %7zu prompt tokens%s: %7zu view tokens, made in %6.2f ms (%5.2f ms with all pieces cached), indexed in %6.2f ms "
                        "(%5.2f ms a next turn, its last read new)\n",
                        ids.size(), diff ? " (diff hint)" : "             ", st.tokens, best, best_cached, best_index, best_next);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* env = std::getenv("NIBBLER_MODEL_DIR");
    std::string model_dir = env && *env ? env : "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview", repo = ".", file = "src/nano/slot_pick.h";
    bool checks_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--repo" && i + 1 < argc) repo = argv[++i];
        else if (a == "--file" && i + 1 < argc) file = argv[++i];
        else if (a == "--checks-only") checks_only = true;
        else return std::printf("usage: nano_views_test [--model-dir dir] [--repo dir] [--file path] [--checks-only]\n"), 1;
    }
    fp4::text::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) return std::printf("FAIL tokenizer: %s\n", err.c_str()), 1;
    const std::string text = read_text(std::filesystem::path(repo) / file);
    if (text.size() < 1000) return std::printf("FAIL cannot read %s (--repo: the repository's root)\n", file.c_str()), 1;
    std::string f = text;
    while (!f.empty() && f.back() == '\n') f.pop_back();
    check_forms();
    std::printf("text forms: %lld checks, %d failed\n", checks, failures);
    check_pieces(tok, f);
    std::printf("pieces and lookup: %lld checks, %d failed\n", checks, failures);
    std::printf("file: %s, %zu bytes\n", file.c_str(), f.size());
    replays(tok, f);
    if (!checks_only) timing(tok, repo);
    std::printf("%s: %lld checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
