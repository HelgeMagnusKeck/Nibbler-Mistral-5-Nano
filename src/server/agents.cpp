// agents.cpp - the agents view of agents.h: tools/llmtop.ps1's monitor code ("Conversations in a server's own request
// monitor") in C++. What a request's input says (task, system prompt, key) is read once per record and kept in the
// record (MonitorRecord::agent_facts); every call copies only a few numbers of each record under its mutex, and the
// list lock only for a copy of the list.
#include "src/server/agents.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <unordered_map>

#include "src/json/json.h"
#include "src/server/util.h"

namespace fp4::server {

// What a request's input says, read once.
struct AgentFacts {
    std::string task;        // the first user message (system reminders taken out), at most 4000 code points
    std::string last_user;   // the latest user message, when the input is whole and has more than one
    std::string project;     // the system prompt's "Working directory: ..."
    std::string key;         // the conversation: a hash of task and system prompt (the record id without a task)
    uint64_t sys_hash = 0;
    bool aux_text = false;   // system prompt or task speak of a summary or a title
    bool title = false;      // ... of a title
    bool input_tools = false;
    bool continues = false;  // the task starts with a summary
    bool subagent = false;
};

namespace {

constexpr size_t kTaskChars = 4000, kSysChars = 2000, kLastUserChars = 2000, kTitleChars = 200;
constexpr size_t kLiveChars = 32000;   // the end of the thinking and the answer the details show
constexpr size_t kArgChars = 4000;
constexpr double kToolWait = 900;      // a tool call without a next request for this long: done

// ---- UTF-8 and text helpers -------------------------------------------------------------------------------------

bool is_lead(char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }

// The code point at s[i] (i advanced past it); U+FFFD for a byte that starts no valid sequence (one byte).
char32_t next_cp(std::string_view s, size_t& i) {
    const auto b = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char c = b(i);
    if (c < 0x80) {
        ++i;
        return c;
    }
    int n = c >= 0xF0 && c <= 0xF4 ? 3 : c >= 0xE0 ? 2 : c >= 0xC2 && c < 0xE0 ? 1 : -1;
    if (n < 0) {
        ++i;
        return 0xFFFD;
    }
    char32_t cp = c & (0x3F >> n);
    for (int k = 1; k <= n; ++k) {
        if (i + k >= s.size() || (b(i + k) & 0xC0) != 0x80) {
            ++i;
            return 0xFFFD;
        }
        cp = (cp << 6) | (b(i + k) & 0x3F);
    }
    if ((n == 2 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) || (n == 3 && (cp < 0x10000 || cp > 0x10FFFF))) {
        ++i;
        return 0xFFFD;
    }
    i += static_cast<size_t>(n) + 1;
    return cp;
}

void put_cp(std::string& out, char32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// Columns a code point takes in a terminal: 0 for combining marks and zero-width ones, 2 for wide (East Asian, emoji).
int cp_width(char32_t c) {
    if ((c >= 0x0300 && c <= 0x036F) || (c >= 0x200B && c <= 0x200F) || (c >= 0xFE00 && c <= 0xFE0F) ||
        (c >= 0x1AB0 && c <= 0x1AFF) || (c >= 0x1DC0 && c <= 0x1DFF) || (c >= 0x20D0 && c <= 0x20FF) || c == 0xFEFF)
        return 0;
    if ((c >= 0x1100 && c <= 0x115F) || (c >= 0x2E80 && c <= 0x303E) || (c >= 0x3041 && c <= 0x33FF) ||
        (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xA000 && c <= 0xA4CF) ||
        (c >= 0xAC00 && c <= 0xD7A3) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFE30 && c <= 0xFE4F) ||
        (c >= 0xFF00 && c <= 0xFF60) || (c >= 0xFFE0 && c <= 0xFFE6) || (c >= 0x1F300 && c <= 0x1F64F) ||
        (c >= 0x1F900 && c <= 0x1F9FF) || (c >= 0x20000 && c <= 0x3FFFD))
        return 2;
    return 1;
}

// Characters a screen must not get: controls (C0 but tab and newline, DEL, C1), line and paragraph separators,
// bidi overrides and isolates. Shown as '?'.
bool unsafe_cp(char32_t c) {
    return (c < 0x20 && c != '\t' && c != '\n') || (c >= 0x7F && c <= 0x9F) || (c >= 0x2028 && c <= 0x202E) ||
           (c >= 0x2066 && c <= 0x2069);
}

// Valid UTF-8 with unsafe characters as '?', tabs as `tab`, carriage returns dropped.
std::string clean(std::string_view s, std::string_view tab) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const char32_t c = next_cp(s, i);
        if (c == '\r') continue;
        if (c == '\t') out += tab;
        else if (unsafe_cp(c)) out += '?';
        else put_cp(out, c);
    }
    return out;
}

bool space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

std::string_view trim(std::string_view s) {
    while (!s.empty() && space(s.front())) s.remove_prefix(1);
    while (!s.empty() && space(s.back())) s.remove_suffix(1);
    return s;
}

size_t count_cps(std::string_view s) {
    size_t n = 0;
    for (char c : s) n += is_lead(c);
    return n;
}

// llmtop's Clip: trimmed, at most n code points, the last one an ellipsis when cut.
std::string clip(std::string_view s, size_t n) {
    s = trim(s);
    if (count_cps(s) <= n) return std::string(s);
    size_t i = 0, k = 0;
    while (i < s.size() && k + 1 < n) {
        next_cp(s, i);
        ++k;
    }
    return std::string(s.substr(0, i)) + "\xE2\x80\xA6";
}

// The last n code points; `cut` set when something was dropped.
std::string_view tail(std::string_view s, size_t n, bool* cut = nullptr) {
    size_t k = 0, i = s.size();
    while (i > 0) {
        --i;
        if (is_lead(s[i]) && ++k == n) break;
    }
    if (cut) *cut = i > 0;
    return s.substr(i);
}

char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }
bool word(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
           static_cast<unsigned char>(c) >= 0x80;
}

// ASCII case-insensitive: does `s` start with `p` (lowercase) at `at`?
bool starts_ci(std::string_view s, std::string_view p, size_t at = 0) {
    if (at > s.size() || s.size() - at < p.size()) return false;
    for (size_t k = 0; k < p.size(); ++k)
        if (lower(s[at + k]) != p[k]) return false;
    return true;
}
size_t find_ci(std::string_view s, std::string_view p) {
    for (size_t i = 0; i + p.size() <= s.size(); ++i)
        if (starts_ci(s, p, i)) return i;
    return std::string_view::npos;
}
bool has_ci(std::string_view s, std::string_view p) { return find_ci(s, p) != std::string_view::npos; }
// A word that starts the text: "you are a subagent\b".
bool starts_word_ci(std::string_view s, std::string_view p) {
    return starts_ci(s, p) && (s.size() == p.size() || !word(s[p.size()]));
}

uint64_t fnv(std::string_view s, uint64_t h = 1469598103934665603ull) {
    for (char c : s) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    return h;
}
std::string hex16(uint64_t v) {
    static const char* d = "0123456789abcdef";
    std::string s(16, '0');
    for (int k = 15; k >= 0; --k, v >>= 4) s[static_cast<size_t>(k)] = d[v & 15];
    return s;
}

// ---- What the input says ----------------------------------------------------------------------------------------

// A message's text: a string, or its text parts joined by newlines (llmtop's Text-Of).
std::string text_of(const json::Value& c) {
    if (c.is_string()) return std::string(c.as_string());
    std::string s;
    bool first = true;
    for (const json::Value& p : c.items()) {
        const std::string_view type = p["type"].as_string(), t = p["text"].as_string();
        if (t.empty() || (type != "text" && type != "input_text" && type != "output_text")) continue;
        if (!first) s += '\n';
        s += t;
        first = false;
    }
    return s;
}

std::string drop_reminders(std::string s) {
    static constexpr std::string_view open = "<system-reminder>", close = "</system-reminder>";
    for (size_t a = s.find(open); a != std::string::npos; a = s.find(open, a)) {
        const size_t b = s.find(close, a + open.size());
        if (b == std::string::npos) break;
        s.erase(a, b + close.size() - a);
    }
    return s;
}

struct Messages {
    std::string sys;
    std::vector<std::string> users;
    void add(const json::Value& m) {
        const std::string_view role = m["role"].as_string();
        if (role == "system" || role == "developer") {
            sys += text_of(m["content"]);
        } else if (role == "user") {
            std::string t(trim(drop_reminders(text_of(m["content"]))));
            if (!t.empty()) users.push_back(std::move(t));
        }
    }
};

// A JSON string literal starting at text[at] (the quote), whole: its value. False when it does not end.
bool string_at(std::string_view text, size_t at, std::string& out) {
    if (at >= text.size() || text[at] != '"') return false;
    size_t e = at + 1;
    while (e < text.size() && text[e] != '"') e += text[e] == '\\' ? 2 : 1;
    if (e >= text.size()) return false;
    json::Document d;
    if (!d.parse(text.substr(at, e - at + 1))) return false;
    out = d.root().as_string();
    return true;
}

// The start of a JSON value the monitor cut (a message whose end is gone), closed so that it parses: the string the
// cut fell in ended (a half escape dropped), then the arrays and objects still open. Empty when it cannot be closed.
std::string close_cut(std::string_view s) {
    std::string open;   // '{' and '[' still open at the cut
    bool in_str = false;
    size_t str_at = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (c == '\\') ++i;
            else if (c == '"') in_str = false;
        } else if (c == '"') {
            in_str = true;
            str_at = i;
        } else if (c == '{' || c == '[') {
            open += c;
        } else if (c == '}' || c == ']') {
            if (open.empty()) return {};
            open.pop_back();
        }
    }
    std::string out(s);
    if (in_str) {
        size_t keep = s.size();   // before a half escape (a lone backslash, cut hex, a high surrogate alone)
        for (size_t i = str_at + 1; i < s.size();) {
            if (s[i] != '\\') {
                ++i;
                continue;
            }
            if (i + 1 >= s.size() || (s[i + 1] == 'u' && i + 6 > s.size())) {
                keep = i;
                break;
            }
            if (s[i + 1] != 'u') {
                i += 2;
                continue;
            }
            const char h = lower(s[i + 3]);
            const bool high = lower(s[i + 2]) == 'd' && (h == '8' || h == '9' || h == 'a' || h == 'b');
            if (high && i + 12 > s.size()) {
                keep = i;
                break;
            }
            i += 6;
        }
        out.resize(keep);
        out += '"';
    } else {
        while (!out.empty() && space(out.back())) out.pop_back();
        if (!out.empty() && out.back() == ',') out.pop_back();
        else if (!out.empty() && out.back() == ':') out += "null";
    }
    for (size_t k = open.size(); k-- > 0;) out += open[k] == '{' ? '}' : ']';
    return out;
}

// An input the monitor cut: the messages it kept, one by one, as the server printed them (indent 2: a message is
// "\n    {\n" ... "\n    }"), the start of the one the cut fell in (closed, so a long first user message keeps its
// start and the request its task and conversation), and a system prompt given as a string beside them (Anthropic,
// Responses).
void scan_cut(std::string_view text, Messages& m) {
    size_t i = text.find("\n  \"messages\": [");
    if (i == std::string_view::npos) i = text.find("\n  \"input\": [");
    if (i != std::string_view::npos) {
        const size_t j = text.find("\n  ]", i);
        const std::string_view span = text.substr(i, j == std::string_view::npos ? std::string_view::npos : j - i + 1);
        json::Document d;
        for (size_t a = span.find("\n    {\n"); a != std::string_view::npos; a = span.find("\n    {\n", a + 1)) {
            const size_t b = span.find("\n    }", a + 6);
            if (b == std::string_view::npos) {
                const std::string closed = j == std::string_view::npos ? close_cut(span.substr(a + 5)) : std::string();
                if (!closed.empty() && d.parse(closed) && d.root().is_object()) m.add(d.root());   // views into `closed`
                break;
            }
            if (d.parse(span.substr(a + 5, b + 6 - (a + 5)))) m.add(d.root());
        }
    }
    if (m.sys.empty()) {
        for (std::string_view k : {std::string_view("\n  \"system\": \""), std::string_view("\n  \"instructions\": \"")}) {
            const size_t at = text.find(k);
            if (at != std::string_view::npos && string_at(text, at + k.size() - 1, m.sys)) break;
        }
    }
}

// llmtop's summary start: ^\W*(context summary|summary of|the following is a summary|this session is being
// continued|<summary>)
bool starts_with_summary(std::string_view t) {
    static constexpr std::string_view starts[] = {"context summary", "summary of", "the following is a summary",
                                                  "this session is being continued", "<summary>"};
    for (size_t i = 0; i <= t.size(); ++i) {
        for (std::string_view p : starts)
            if (starts_ci(t, p, i)) return true;
        if (i == t.size() || word(t[i])) break;
    }
    return false;
}

std::shared_ptr<const AgentFacts> read_facts(std::string_view input, bool cut, std::string_view id) {
    auto f = std::make_shared<AgentFacts>();
    Messages m;
    bool whole = false;
    json::Document doc;
    json::ParseOptions po;
    po.max_nodes = 1u << 24;
    if (!cut && doc.parse(input, po) && doc.root().is_object()) {
        whole = true;
        const json::Value& root = doc.root();
        const json::Value* msgs = root.find("messages");
        if (!msgs || !msgs->is_array()) msgs = root.find("input");
        if (msgs && msgs->is_string()) {   // Responses: the input as one user message
            std::string t(trim(drop_reminders(std::string(msgs->as_string()))));
            if (!t.empty()) m.users.push_back(std::move(t));
        } else if (msgs) {
            for (const json::Value& x : msgs->items()) m.add(x);
        }
        if (m.sys.empty()) m.sys = text_of(root["system"]);
        if (m.sys.empty()) m.sys = std::string(root["instructions"].as_string());
        f->input_tools = root["tools"].size() > 0;
    } else {
        scan_cut(input, m);
    }
    if (!m.users.empty()) f->task = clip(m.users.front(), kTaskChars);
    if (whole && m.users.size() > 1) f->last_user = clip(m.users.back(), kLastUserChars);
    const std::string sys = clip(m.sys, kSysChars);
    f->key = f->task.empty() ? std::string(id) : hex16(fnv(sys, fnv(f->task + "\n")));
    f->sys_hash = fnv(sys);
    f->title = has_ci(m.sys, "title") || has_ci(f->task, "title");
    f->aux_text = f->title || has_ci(m.sys, "summar") || has_ci(f->task, "summar");
    f->continues = starts_with_summary(f->task);
    f->subagent = has_ci(m.sys, "file search specialist") || starts_word_ci(f->task, "you are a subagent");
    if (const size_t w = find_ci(m.sys, "working directory:"); w != std::string::npos) {
        size_t a = w + 18;
        while (a < m.sys.size() && m.sys[a] == ' ') ++a;
        const size_t e = m.sys.find_first_of("\r\n", a);
        f->project = clean(trim(std::string_view(m.sys).substr(a, e == std::string::npos ? std::string::npos : e - a)), " ");
    }
    return f;
}

// ---- The title of a task (llmtop's Task-Title) ------------------------------------------------------------------

bool tag_char(char c) { return word(c) || c == '-'; }

// "<name>" alone: ^<[\w-]+>$
bool bare_tag(std::string_view l) {
    if (l.size() < 3 || l.front() != '<' || l.back() != '>') return false;
    for (char c : l.substr(1, l.size() - 2))
        if (!tag_char(c)) return false;
    return true;
}

// The length of a tag at the start: ^</?[\w-]+(\s[^>]*)?> (`closing`: only "</name>"), 0 if none.
size_t tag_at(std::string_view l, bool allow_close, bool closing = false) {
    size_t i = 1;
    if (l.empty() || l[0] != '<') return 0;
    if (l.size() > 1 && l[1] == '/') {
        if (!allow_close) return 0;
        ++i;
    } else if (closing) {
        return 0;
    }
    const size_t name = i;
    while (i < l.size() && tag_char(l[i])) ++i;
    if (i == name || i >= l.size()) return 0;
    if (l[i] == '>') return i + 1;
    if (closing || !space(l[i])) return 0;
    const size_t gt = l.find('>', i);
    return gt == std::string_view::npos ? 0 : gt + 1;
}

// ^#+\s*(objective|goal|task)\b
bool goal_heading(std::string_view l) {
    size_t i = 0;
    while (i < l.size() && l[i] == '#') ++i;
    if (i == 0) return false;
    while (i < l.size() && space(l[i])) ++i;
    for (std::string_view w : {"objective", "goal", "task"})
        if (starts_ci(l, w, i) && (i + w.size() == l.size() || !word(l[i + w.size()]))) return true;
    return false;
}

std::string task_title(std::string_view task) {
    std::vector<std::string_view> lines;
    for (size_t a = 0; a <= task.size();) {
        size_t e = task.find('\n', a);
        if (e == std::string_view::npos) e = task.size();
        const std::string_view l = trim(task.substr(a, e - a));
        if (!l.empty()) lines.push_back(l);
        a = e + 1;
    }
    std::string_view title;
    bool found = false;
    if (!lines.empty()) {
        const std::string_view l0 = lines[0];
        std::string_view s0 = l0;
        if (starts_ci(s0, "context ")) s0.remove_prefix(8);
        const bool summary_head = starts_ci(s0, "summary") && (s0.size() == 7 || (s0.size() == 8 && s0[7] == ':'));
        if (bare_tag(l0) || summary_head) {   // Cline: "Context summary:" + "## Goal"
            for (size_t i = 0; i + 1 < lines.size(); ++i)
                if (goal_heading(lines[i])) {
                    title = lines[i + 1];
                    found = true;
                    break;
                }
        }
    }
    if (!found)
        for (std::string_view x : lines) {
            if (tag_at(x, true) == x.size() || starts_word_ci(x, "you are a subagent") ||
                starts_word_ci(x, "the following is a summary"))
                continue;
            title = x;
            found = true;
            break;
        }
    if (!found && !lines.empty()) title = lines[0];
    // Cline puts the user's words in a tag on the same line: <user_input mode="act">...</user_input>
    if (const size_t n = tag_at(title, false)) title = trim(title.substr(n));
    if (const size_t lt = title.rfind("</"); lt != std::string_view::npos && tag_at(title.substr(lt), true, true) == title.size() - lt)
        title = trim(title.substr(0, lt));
    if (!title.empty() && title[0] == '#') {
        while (!title.empty() && title[0] == '#') title.remove_prefix(1);
        while (!title.empty() && space(title[0])) title.remove_prefix(1);
    }
    if (title.size() > 1 && (title[0] == '-' || title[0] == '*') && space(title[1])) {
        title.remove_prefix(1);
        while (!title.empty() && space(title[0])) title.remove_prefix(1);
    }
    std::string t;
    for (size_t i = 0; i < title.size(); ++i) {
        if (title[i] == '*' && i + 1 < title.size() && title[i + 1] == '*') {
            ++i;
            continue;
        }
        t += title[i];
    }
    if (!t.empty() && t.back() == ':') t.pop_back();
    return clip(clean(t, " "), kTitleChars);
}

// ---- A tool call's main argument (llmtop's Arg-Text) ------------------------------------------------------------

constexpr std::string_view kArgKeys[] = {"filePath", "file_path", "path",  "files",       "paths",
                                         "command",  "commands",  "pattern", "query",     "queries",
                                         "url",      "description", "prompt"};

std::string compact(const json::Value& v) {
    std::string s;
    json::dump(v, s, {.ensure_ascii = false});
    return s;
}

// An argument as text: a list one item per line, a file by its path.
std::string value_text(const json::Value& v) {
    if (v.is_string()) return std::string(v.as_string());
    if (!v.is_array()) return compact(v);
    std::string s;
    bool first = true;
    for (const json::Value& x : v.items()) {
        if (!first) s += '\n';
        first = false;
        if (x.is_string()) s += x.as_string();
        else if (const json::Value* p = x.find("path"); p && !p->is_null() && !(p->is_string() && p->as_string().empty()))
            s += p->is_string() ? std::string(p->as_string()) : compact(*p);
        else s += compact(x);
    }
    return s;
}

// The inside of a JSON string as far as it came (an escape cut off mid-way dropped).
std::string unescape_partial(std::string_view r) {
    std::string out;
    char32_t high = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        if (r[i] != '\\') {
            out += r[i];
            continue;
        }
        if (i + 1 >= r.size()) break;
        const char e = r[++i];
        if (e == 'u') {
            if (i + 4 >= r.size()) break;
            char32_t cp = 0;
            bool ok = true;
            for (size_t k = 1; k <= 4; ++k) {
                const char h = r[i + k];
                cp <<= 4;
                if (h >= '0' && h <= '9') cp |= static_cast<char32_t>(h - '0');
                else if (lower(h) >= 'a' && lower(h) <= 'f') cp |= static_cast<char32_t>(lower(h) - 'a' + 10);
                else ok = false;
            }
            i += 4;
            if (!ok) continue;
            if (cp >= 0xD800 && cp <= 0xDBFF) {
                high = cp;
                continue;
            }
            if (cp >= 0xDC00 && cp <= 0xDFFF) {
                put_cp(out, high ? 0x10000 + ((high - 0xD800) << 10) + (cp - 0xDC00) : 0xFFFD);
                high = 0;
                continue;
            }
            put_cp(out, cp);
        } else {
            out += e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == 'b' ? '\b' : e == 'f' ? '\f' : e;
        }
        high = 0;
    }
    return out;
}

// After a key's closing quote: \s*:\s*(?:\[\s*(?:\{\s*"path"\s*:\s*)?)?"  then the string as far as it came.
bool value_after(std::string_view raw, size_t i, std::string& out) {
    auto ws = [&] {
        while (i < raw.size() && space(raw[i])) ++i;
    };
    ws();
    if (i >= raw.size() || raw[i] != ':') return false;
    ++i;
    ws();
    if (i < raw.size() && raw[i] == '[') {
        ++i;
        ws();
        if (i < raw.size() && raw[i] == '{') {
            ++i;
            ws();
            if (raw.substr(i, 6) != "\"path\"") return false;
            i += 6;
            ws();
            if (i >= raw.size() || raw[i] != ':') return false;
            ++i;
            ws();
        }
    }
    if (i >= raw.size() || raw[i] != '"') return false;
    const size_t a = ++i;
    while (i < raw.size() && raw[i] != '"') i += raw[i] == '\\' ? 2 : 1;
    out = unescape_partial(raw.substr(a, std::min(i, raw.size()) - a));
    return true;
}

std::string arg_text(std::string_view raw, size_t max) {
    json::Document d;
    if (d.parse(raw) && d.root().is_object()) {
        const json::Value& a = d.root();
        for (std::string_view k : kArgKeys) {
            const json::Value* v = a.find(k);
            if (!v || v->is_null() || (v->is_string() && v->as_string().empty()) || (v->is_array() && v->size() == 0))
                continue;
            return clip(value_text(*v), max);
        }
        std::string s;
        for (const json::Member& m : a.members()) {
            if (!s.empty()) s += ", ";
            s += std::string(m.key) + ": " + value_text(m.value);
        }
        return clip(s, max);
    }
    // Still streaming: the main argument as far as it came, else the first text value (an editor's new text often
    // comes before its path). The live view follows the end as it grows.
    std::string t;
    bool hit = false;
    for (std::string_view k : kArgKeys) {
        const std::string q = "\"" + std::string(k) + "\"";
        for (size_t at = raw.find(q); at != std::string_view::npos && !hit; at = raw.find(q, at + 1))
            hit = value_after(raw, at + q.size(), t);
        if (hit) break;
    }
    for (size_t at = raw.find('"'); at != std::string_view::npos && !hit; at = raw.find('"', at + 1)) {
        size_t e = at + 1;
        while (e < raw.size() && raw[e] != '"' && raw[e] != '\\') ++e;
        if (e < raw.size() && raw[e] == '"') hit = value_after(raw, e + 1, t);
    }
    if (!hit) return {};
    return max >= 1000 ? std::string(tail(t, max)) : clip(t, max);
}

// ---- Wrapping -----------------------------------------------------------------------------------------------------

// Lines of at most `width` columns, broken at spaces where possible (llmtop's Wrap: tabs as 4 spaces, runs of blank
// lines as one, none first). width <= 0: one line per line of the text.
std::vector<std::string> wrap(std::string_view text, int width) {
    std::vector<std::string> out;
    const std::string all = clean(text, "    ");
    bool blank = false;
    for (size_t a = 0; a <= all.size();) {
        size_t e = all.find('\n', a);
        if (e == std::string::npos) e = all.size();
        std::string_view rest = std::string_view(all).substr(a, e - a);
        a = e + 1;
        while (!rest.empty() && space(rest.back())) rest.remove_suffix(1);
        if (rest.empty()) {
            if (!blank && !out.empty()) out.emplace_back();
            blank = true;
            continue;
        }
        blank = false;
        if (width <= 0) {
            out.emplace_back(rest);
            continue;
        }
        const size_t w = static_cast<size_t>(width);
        for (;;) {
            // The longest prefix of at most w columns, and the last space that starts at a column <= w.
            size_t i = 0, col = 0, fit = 0, sp = std::string_view::npos, sp_col = 0;
            while (i < rest.size()) {
                if (rest[i] == ' ' && col <= w) {
                    sp = i;
                    sp_col = col;
                }
                const size_t at = i;
                const int cw = cp_width(next_cp(rest, i));
                if (col + static_cast<size_t>(cw) > w) {
                    i = at;
                    break;
                }
                col += static_cast<size_t>(cw);
                fit = i;
            }
            if (i >= rest.size()) break;   // all of it fits
            if (i < rest.size() && rest[i] == ' ') {
                sp = i;
                sp_col = col;
            }
            size_t cut = sp != std::string_view::npos && sp_col * 2 >= w ? sp : fit;
            if (cut == 0) {   // one character wider than the width: it gets a line of its own
                size_t k = 0;
                next_cp(rest, k);
                cut = k;
            }
            std::string_view line = rest.substr(0, cut);
            while (!line.empty() && space(line.back())) line.remove_suffix(1);
            out.emplace_back(line);
            rest.remove_prefix(cut);
            while (!rest.empty() && space(rest.front())) rest.remove_prefix(1);
            if (rest.empty()) break;
        }
        if (!rest.empty()) out.emplace_back(rest);
    }
    while (!out.empty() && out.back().empty()) out.pop_back();
    return out;
}

// ---- Grouping -----------------------------------------------------------------------------------------------------

enum class St : uint8_t { queued, generating, completed, error };

// What one call needs of a record, copied under its mutex.
struct View {
    std::shared_ptr<MonitorRecord> rec;
    std::shared_ptr<const AgentFacts> facts;
    std::string id;
    double started = 0, finished = -1;
    St state = St::queued;
    bool out = false, think = false, tools_offered = false;
    int32_t calls = 0, slot = -1, prompt_tokens = 0, output_tokens = 0;
    size_t input_chars = 0;
    bool aux = false;
    std::string group;
    bool running() const { return finished < 0; }
    const std::string& key() const { return facts ? facts->key : id; }
};

View read_view(const std::shared_ptr<MonitorRecord>& rp) {
    View v;
    v.rec = rp;
    std::string input;
    bool cut = false, parse = false;
    {
        std::lock_guard lock(rp->mu);
        const MonitorRecord& r = *rp;
        v.id = r.id;
        v.started = r.started_at;
        v.finished = r.finished_at;
        v.state = r.state == "queued" ? St::queued : r.state == "generating" ? St::generating
                : r.state == "error" ? St::error : St::completed;
        v.out = !r.output.text.empty();
        v.think = !r.reasoning.text.empty();
        v.tools_offered = r.tools != "[]";
        v.calls = static_cast<int32_t>(r.calls.size());
        v.slot = r.slot;
        v.prompt_tokens = r.prompt_tokens;
        v.output_tokens = r.output_tokens;
        v.input_chars = r.input.chars;
        v.facts = r.agent_facts;
        if (!v.facts && !r.input.text.empty()) {   // the input is added in one piece: once there, it is whole
            input = r.input.text;
            cut = r.input.cut;
            parse = true;
        }
    }
    if (parse) {
        std::shared_ptr<const AgentFacts> f = read_facts(input, cut, v.id);
        std::lock_guard lock(rp->mu);
        if (!rp->agent_facts) rp->agent_facts = std::move(f);
        v.facts = rp->agent_facts;
    }
    // A request without tools that asks for a summary or a title belongs to the conversation beside it.
    v.aux = v.facts && v.facts->aux_text && !v.facts->input_tools && !v.tools_offered;
    return v;
}

struct Group {
    std::string key;
    std::vector<size_t> members;   // indexes into the views, oldest first
    size_t pick = 0;               // the request whose state the agent shows
};

// The records within the window, grouped into conversations (llmtop's Get-Agents).
void collect(const Monitor& mon, double now, double window_s, std::vector<View>& views, std::vector<Group>& groups) {
    for (const auto& rp : mon.snapshot()) {
        View v = read_view(rp);
        if (now - (v.running() ? now : v.finished) > window_s) continue;
        views.push_back(std::move(v));
    }
    std::sort(views.begin(), views.end(), [](const View& a, const View& b) {
        return a.started != b.started ? a.started < b.started : a.id < b.id;
    });
    // Which agent each request belongs to: its conversation's, or for a conversation that starts with a summary, the
    // latest one with the same system prompt before it (the client compacted it).
    std::unordered_map<std::string, std::string> to;
    std::unordered_map<std::string, double> last_at;
    std::unordered_map<std::string, uint64_t> sys_of;
    std::vector<size_t> mains;
    for (size_t i = 0; i < views.size(); ++i) {
        View& r = views[i];
        if (r.aux) continue;
        const std::string& key = r.key();
        auto it = to.find(key);
        if (it == to.end()) {
            std::string g = key;
            if (r.facts && r.facts->continues) {
                const std::string* best = nullptr;
                for (const auto& [gk, at] : last_at)
                    if (gk != key && sys_of[gk] == r.facts->sys_hash && (!best || at > last_at.at(*best))) best = &gk;
                if (best) g = *best;
            }
            it = to.emplace(key, g).first;
        }
        r.group = it->second;
        last_at[r.group] = r.started;
        sys_of[r.group] = r.facts ? r.facts->sys_hash : 0;
        mains.push_back(i);
    }
    // A summary or title request goes to the conversation nearest in time.
    for (View& r : views) {
        if (!r.aux) continue;
        r.group = r.key();
        double gap = std::numeric_limits<double>::max();
        for (size_t m : mains)
            if (const double d = std::abs(views[m].started - r.started); d < gap) {
                gap = d;
                r.group = views[m].group;
            }
    }
    std::unordered_map<std::string, size_t> at;
    for (size_t i = 0; i < views.size(); ++i) {
        auto [it, fresh] = at.emplace(views[i].group, groups.size());
        if (fresh) groups.push_back({views[i].group, {}, 0});
        groups[it->second].members.push_back(i);
    }
    // The request shown: the latest running one, else the latest; a conversation's own requests before its helpers.
    for (Group& g : groups) {
        int best_rank = -1;
        for (size_t i : g.members) {
            const int rank = (views[i].running() ? 2 : 0) + (views[i].aux ? 0 : 1);
            if (rank >= best_rank) {
                best_rank = rank;
                g.pick = i;
            }
        }
    }
}

const char* state_of(const View& v, double now) {
    if (!v.running()) {
        if (v.state == St::error) return "error";   // the details show it
        if (v.calls > 0 && now - v.finished <= kToolWait) return "tool";   // the client runs it
        return "done";
    }
    if (v.state == St::queued) return "waiting";
    if (v.calls > 0) return "calling";
    if (v.out) return "writing";
    if (v.think) return "thinking";
    return "reading";
}

}  // namespace

std::vector<AgentRow> list_agents(const Monitor& mon, double now_s, double window_s, size_t max_rows) {
    std::vector<View> views;
    std::vector<Group> groups;
    collect(mon, now_s, window_s, views, groups);
    std::vector<AgentRow> rows;
    rows.reserve(groups.size());
    for (const Group& g : groups) {
        const View& v = views[g.pick];
        AgentRow a;
        a.key = g.key;
        a.state = state_of(v, now_s);
        a.active = v.running();
        a.slot = a.active ? v.slot : -1;
        a.ctx_tokens = v.prompt_tokens > 0 ? v.prompt_tokens + v.output_tokens : static_cast<int32_t>(v.input_chars / 4);
        a.requests = static_cast<int32_t>(g.members.size());
        const View* first_main = nullptr;
        bool all_aux = true;
        a.started_at = views[g.members.front()].started;
        for (size_t i : g.members) {
            const View& x = views[i];
            a.tools += x.calls;
            if (!x.running()) a.last_at = std::max(a.last_at, x.finished);
            if (!x.aux) {
                all_aux = false;
                if (!first_main && x.facts && !x.facts->task.empty()) first_main = &x;
            }
        }
        if (a.active) a.last_at = now_s;
        const View& head = views[g.members.front()];
        if (all_aux) a.kind = head.facts && head.facts->title ? "title" : "summary";
        else a.kind = first_main && first_main->facts->subagent ? "subagent" : "main";
        // The title: the conversation's own first task; a title or summary request's text only when the group has
        // nothing else (a helper that joined never names another conversation).
        const View* tv = first_main;
        if (!tv && all_aux)
            for (size_t i : g.members)
                if (views[i].facts && !views[i].facts->task.empty()) {
                    tv = &views[i];
                    break;
                }
        a.title = tv ? task_title(tv->facts->task) : std::string();
        if (a.title.empty()) a.title = "request " + head.id;
        rows.push_back(std::move(a));
    }
    std::sort(rows.begin(), rows.end(), [](const AgentRow& x, const AgentRow& y) {
        if (x.active != y.active) return x.active;
        const double kx = x.active ? x.started_at : x.last_at, ky = y.active ? y.started_at : y.last_at;
        return kx != ky ? kx > ky : x.key < y.key;
    });
    if (rows.size() > max_rows) rows.resize(max_rows);
    return rows;
}

std::vector<DetailLine> agent_details(const Monitor& mon, std::string_view key, int width) {
    std::vector<DetailLine> out;
    std::vector<View> views;
    std::vector<Group> groups;
    const double now = unix_now();
    collect(mon, now, std::numeric_limits<double>::infinity(), views, groups);
    const Group* g = nullptr;
    for (const Group& x : groups)
        if (x.key == key) g = &x;
    if (!g) return out;
    const View& v = views[g->pick];
    std::string task, last_user, project;
    const bool all_aux = std::all_of(g->members.begin(), g->members.end(), [&](size_t i) { return views[i].aux; });
    for (size_t i : g->members)   // the conversation's own task, as for the title (a helper's only when alone)
        if (views[i].facts && !views[i].facts->task.empty() && (all_aux || !views[i].aux)) {
            task = views[i].facts->task;
            break;
        }
    if (v.facts) {
        last_user = v.facts->last_user;
        project = v.facts->project;
    }
    // The latest request's texts: their ends, as they stream.
    std::string reasoning, answer, error;
    bool reasoning_cut = false, answer_cut = false;
    std::vector<std::pair<std::string, std::string>> calls;
    {
        std::lock_guard lock(v.rec->mu);
        const MonitorRecord& r = *v.rec;
        reasoning = tail(r.reasoning.text, kLiveChars, &reasoning_cut);
        answer = tail(r.output.text, kLiveChars, &answer_cut);
        error = r.error;
        for (const auto& c : r.calls) calls.emplace_back(c.name, c.arguments.text);
    }
    auto add = [&](DetailLine::Kind kind, std::string_view text) {
        for (std::string& l : wrap(text, width)) out.push_back({kind, std::move(l)});
    };
    auto head = [&](std::string_view label) { out.push_back({DetailLine::info, std::string(label)}); };
    static const std::string kEll = "\xE2\x80\xA6";

    head("task");
    if (task.empty()) out.push_back({DetailLine::info, "(no user message)"});
    else add(DetailLine::text, task);
    if (!project.empty()) out.push_back({DetailLine::info, "project: " + project});
    if (!last_user.empty() && trim(last_user) != trim(task)) {
        head("latest instruction");
        add(DetailLine::text, last_user);
    }
    if (!error.empty()) {
        head("error");
        add(DetailLine::info, error);
    }
    if (!reasoning.empty()) {
        head("thinking");
        add(DetailLine::thinking, reasoning_cut ? kEll + reasoning : reasoning);
    }
    if (!answer.empty()) {
        head("answer");
        add(DetailLine::answer, answer_cut ? kEll + answer : answer);
    }
    if (!calls.empty()) {
        head(calls.size() == 1 ? "tool call" : "tool calls");
        for (const auto& [name, args] : calls) {
            const std::string a = arg_text(args, kArgChars);
            add(DetailLine::call, a.empty() ? name : name + "  " + a);
        }
    }
    if (reasoning.empty() && answer.empty() && calls.empty()) {
        const std::string_view st = state_of(v, now);
        out.push_back({DetailLine::info, st == "waiting"   ? "Waiting for a slot."
                                         : st == "reading" ? "Reading the prompt."
                                                           : "Nothing written."});
    }
    return out;
}

}  // namespace fp4::server
