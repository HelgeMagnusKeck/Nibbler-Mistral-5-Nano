// tool_images.cpp - the rewrite of tool_images.h: a line scanner finds the header pairs of a result text, and for the
// AI SDK's JSON form a small scanner finds the escaped bytes of each "result" string, so that everything around the
// edited bodies stays byte for byte as the client sent it (and the prompt's prefix with it).
#include "src/server/tool_images.h"

#include <algorithm>
#include <utility>

namespace fp4::server {

namespace {

constexpr size_t kHeaderLines = 8;   // lines between Content-Type and the body ("Size: ...", an empty line)

char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }

bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i)
        if (lower(s[i]) != prefix[i]) return false;
    return true;
}

bool blank(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

std::string_view trim(std::string_view s) {
    while (!s.empty() && blank(s.front())) s.remove_prefix(1);
    while (!s.empty() && blank(s.back())) s.remove_suffix(1);
    return s;
}

struct Line {
    size_t begin = 0, end = 0, next = 0;   // end before "\r\n" or "\n"; next: the following line's start
};

Line line_at(std::string_view t, size_t at) {
    const size_t nl = t.find('\n', at);
    Line l{at, nl == std::string_view::npos ? t.size() : nl, nl == std::string_view::npos ? t.size() : nl + 1};
    if (l.end > l.begin && t[l.end - 1] == '\r') --l.end;
    return l;
}

// A result's head at line start `at`: "URL: http(s)://..." and then "Content-Type: ...".
struct Head {
    size_t begin = 0;        // the URL line
    size_t after = 0;        // the line after Content-Type
    std::string_view url, type;
};

bool head_at(std::string_view t, size_t at, Head& h) {
    const Line a = line_at(t, at);
    const std::string_view u = t.substr(a.begin, a.end - a.begin);
    if (!starts_with_ci(u, "url:")) return false;
    const std::string_view url = trim(u.substr(4));
    if (!starts_with_ci(url, "http://") && !starts_with_ci(url, "https://")) return false;
    if (a.next >= t.size()) return false;
    const Line b = line_at(t, a.next);
    const std::string_view c = t.substr(b.begin, b.end - b.begin);
    if (!starts_with_ci(c, "content-type:")) return false;
    h = {at, b.next, url, trim(c.substr(13))};
    return true;
}

// "image/png; charset=binary" -> "image/png"; empty unless it is a picture type the tower may take (an SVG is
// XML text, readable as it was sent).
std::string picture_type(std::string_view type) {
    std::string m;
    for (const char c : type) {
        if (c == ';' || blank(c)) break;
        m += lower(c);
    }
    if (!m.starts_with("image/") || m.size() == 6 || m == "image/svg+xml") return {};
    return m;
}

std::string one_line(std::string_view s) {
    std::string o;
    for (const char c : s.substr(0, 300)) o += c == '\r' || c == '\n' ? ' ' : c;
    return o;
}

// The plain form: every head at a line start (`first_only`: only one at the text's start, as in a JSON result).
// Accepted pictures are numbered from base + 1 on, their URLs appended to `urls`.
bool rewrite_plain(std::string_view t, const PictureCheck& check, size_t base, std::string& out,
                   std::vector<std::string>& urls, ToolImageCount& count, bool first_only) {
    std::vector<Head> heads;
    if (first_only) {
        size_t at = 0;
        while (at < t.size() && blank(t[at])) ++at;
        while (at > 0 && t[at - 1] != '\n') --at;   // back to its line's start
        if (Head h; head_at(t, at, h)) heads.push_back(h);
    } else {
        for (size_t at = 0; at < t.size(); at = line_at(t, at).next)
            if (Head h; head_at(t, at, h)) heads.push_back(h);
    }
    std::string text;
    size_t pos = 0;
    bool any = false;
    for (size_t i = 0; i < heads.size(); ++i) {
        const Head& h = heads[i];
        const std::string type = picture_type(h.type);
        if (type.empty()) continue;
        const size_t end = i + 1 < heads.size() ? heads[i + 1].begin : t.size();
        // the body: after "--- Content ---", or else after the first empty line of the head
        size_t body = std::string_view::npos, empty = std::string_view::npos;
        size_t at = h.after;
        for (size_t n = 0; n < kHeaderLines && at < end; ++n) {
            const Line l = line_at(t, at);
            const std::string_view s = trim(t.substr(l.begin, l.end - l.begin));
            if (s == "--- Content ---") {
                body = l.next;
                break;
            }
            if (s.empty() && empty == std::string_view::npos) empty = l.next;
            at = l.next;
        }
        if (body == std::string_view::npos) body = empty;
        if (body == std::string_view::npos || body > end) continue;
        const std::string why = check(h.url);
        text.append(t.substr(pos, body - pos));
        if (why.empty()) {
            urls.emplace_back(h.url);
            ++count.attached;
            text += "[" + type + " picture, not text: the server fetched it from the URL above and shows it after this "
                    "tool result as image " + std::to_string(base + urls.size()) + "]";
        } else {
            ++count.failed;
            text += "[" + type + " picture, not text: the server could not fetch it: " + one_line(why) + "]";
        }
        if (end < t.size()) text += "\n\n";   // the next result's head on a line of its own
        pos = end;
        any = true;
    }
    if (!any) return false;
    text.append(t.substr(pos));
    out = std::move(text);
    return true;
}

// ---- the JSON form: [{"query": "<url>", "result": "<text>"}, ...] as JSON text

size_t skip_ws(std::string_view t, size_t i) {
    while (i < t.size() && blank(t[i])) ++i;
    return i;
}

size_t skip_string(std::string_view t, size_t i) {   // t[i] is the opening quote; returns the index after the closing one
    for (++i; i < t.size(); ++i) {
        if (t[i] == '\\') ++i;
        else if (t[i] == '"') return i + 1;
    }
    return t.size();
}

size_t skip_value(std::string_view t, size_t i) {
    i = skip_ws(t, i);
    if (i >= t.size()) return i;
    if (t[i] == '"') return skip_string(t, i);
    if (t[i] == '[' || t[i] == '{') {
        int depth = 0;
        while (i < t.size()) {
            const char c = t[i];
            if (c == '"') {
                i = skip_string(t, i);
                continue;
            }
            if (c == '[' || c == '{') ++depth;
            else if ((c == ']' || c == '}') && --depth == 0) return i + 1;
            ++i;
        }
        return i;
    }
    while (i < t.size() && t[i] != ',' && t[i] != ']' && t[i] != '}' && !blank(t[i])) ++i;
    return i;
}

// The escaped bytes (between the quotes) of each object's "result" string in a JSON array; `t` is valid JSON.
std::vector<std::pair<size_t, size_t>> result_ranges(std::string_view t) {
    std::vector<std::pair<size_t, size_t>> r;
    size_t i = skip_ws(t, 0);
    if (i >= t.size() || t[i] != '[') return r;
    ++i;
    for (;;) {
        i = skip_ws(t, i);
        if (i >= t.size() || t[i] == ']') break;
        if (t[i] == ',') {
            ++i;
            continue;
        }
        if (t[i] != '{') {
            i = skip_value(t, i);
            continue;
        }
        ++i;
        std::pair<size_t, size_t> last{0, 0};
        bool found = false;
        for (;;) {
            i = skip_ws(t, i);
            if (i >= t.size()) return r;
            if (t[i] == '}') {
                ++i;
                break;
            }
            if (t[i] == ',') {
                ++i;
                continue;
            }
            if (t[i] != '"') return r;
            const size_t k = i;
            i = skip_string(t, i);
            const std::string_view key = t.substr(k + 1, i - k - 2);
            i = skip_ws(t, i);
            if (i < t.size() && t[i] == ':') ++i;
            const size_t v = skip_ws(t, i);
            i = skip_value(t, v);
            if (key == "result" && v < t.size() && t[v] == '"') {   // a repeated key: the last counts, as in the tree
                last = {v + 1, i - 1};
                found = true;
            }
        }
        if (found) r.push_back(last);
    }
    return r;
}

// 1: rewritten, 0: JSON without a picture result, -1: not the JSON form.
int rewrite_json(std::string_view t, const PictureCheck& check, size_t base, std::string& out,
                 std::vector<std::string>& urls, ToolImageCount& count) {
    const size_t lead = skip_ws(t, 0);
    if (lead >= t.size() || t[lead] != '[') return -1;
    json::ParseOptions po;
    po.max_nodes = 1u << 22;
    json::Document doc;
    if (!doc.parse(t, po) || !doc.root().is_array()) return -1;
    std::string text;
    size_t pos = 0;
    bool any = false;
    for (const auto& [begin, end] : result_ranges(t)) {
        json::Document one;
        if (!one.parse(t.substr(begin - 1, end - begin + 2)) || !one.root().is_string()) continue;
        std::string edited;
        if (!rewrite_plain(one.root().as_string(), check, base, edited, urls, count, true)) continue;
        std::string quoted;
        json::dump(json::Value::string(edited), quoted, {.ensure_ascii = false});   // as JSON.stringify escapes
        text.append(t.substr(pos, begin - pos));
        text.append(quoted, 1, quoted.size() - 2);
        pos = end;
        any = true;
    }
    if (!any) return 0;
    text.append(t.substr(pos));
    out = std::move(text);
    return 1;
}

// ---- the tree

std::string_view keep(JsonStore& st, std::string s) {
    st.strings.push_back(std::make_unique<std::string>(std::move(s)));
    return *st.strings.back();
}

json::Value array_of(JsonStore& st, std::span<const json::Value> v) {
    st.arrays.push_back(std::make_unique<json::Value[]>(v.size()));
    std::copy(v.begin(), v.end(), st.arrays.back().get());
    return json::Value::array(std::span<const json::Value>(st.arrays.back().get(), v.size()));
}

json::Value object_of(JsonStore& st, std::span<const json::Member> v) {
    st.objects.push_back(std::make_unique<json::Member[]>(v.size()));
    std::copy(v.begin(), v.end(), st.objects.back().get());
    return json::Value::object(std::span<const json::Member>(st.objects.back().get(), v.size()));
}

// `obj` with member `key` set to `value` (added at the end when it has none).
json::Value with_member(JsonStore& st, const json::Value& obj, std::string_view key, const json::Value& value) {
    std::vector<json::Member> m(obj.members().begin(), obj.members().end());
    bool set = false;
    for (json::Member& x : m)
        if (x.key == key) {
            x.value = value;
            set = true;
        }
    if (!set) m.push_back({key, value});
    return object_of(st, m);
}

// The text worth a closer look: a URL line and a Content-Type line somewhere in it. Every tool message of every
// request passes here, file contents of hundreds of KB among them, so this is plain find (memchr speed) in the two
// spellings clients write, not a case-blind search.
bool candidate(std::string_view t) {
    constexpr auto npos = std::string_view::npos;
    return (t.find("URL:") != npos || t.find("url:") != npos) &&
           (t.find("Content-Type:") != npos || t.find("content-type:") != npos);
}

bool rewrite_message(const json::Value& msg, const PictureCheck& check, JsonStore& st, ToolImageCount& count,
                     json::Value& out) {
    const json::Value& content = msg["content"];
    std::vector<std::string> urls;
    std::vector<json::Value> parts;
    bool changed = false;
    const auto edit = [&](std::string_view text, std::string_view& edited) {
        if (!candidate(text)) return false;
        std::string t;
        if (!rewrite_tool_text(text, check, urls.size() + 1, t, urls, count)) return false;
        edited = keep(st, std::move(t));
        return true;
    };
    std::string_view edited;
    if (content.is_string()) {
        if (!edit(content.as_string(), edited)) return false;
        const json::Member part[2] = {{"type", json::Value::string("text")}, {"text", json::Value::string(edited)}};
        parts.push_back(object_of(st, part));
        changed = true;
    } else if (content.is_array()) {
        for (const json::Value& p : content.items()) {
            const std::string_view type = p["type"].as_string();
            if (p.is_string() && edit(p.as_string(), edited)) {
                parts.push_back(json::Value::string(edited));
                changed = true;
            } else if (p.is_object() && (p["type"].is_null() || type == "text" || type == "input_text") &&
                       p["text"].is_string() && edit(p["text"].as_string(), edited)) {
                parts.push_back(with_member(st, p, "text", json::Value::string(edited)));
                changed = true;
            } else {
                parts.push_back(p);
            }
        }
    }
    if (!changed) return false;
    for (const std::string& u : urls) {
        const json::Member url[1] = {{"url", json::Value::string(keep(st, u))}};
        const json::Member part[2] = {{"type", json::Value::string("image_url")}, {"image_url", object_of(st, url)}};
        parts.push_back(object_of(st, part));
    }
    out = with_member(st, msg, "content", array_of(st, parts));
    return true;
}

}  // namespace

bool rewrite_tool_text(std::string_view text, const PictureCheck& check, size_t first_number, std::string& out,
                       std::vector<std::string>& urls, ToolImageCount& count) {
    const size_t base = first_number > 0 ? first_number - 1 : 0;
    std::vector<std::string> mine;
    ToolImageCount c;
    std::string t;
    const int j = rewrite_json(text, check, base, t, mine, c);
    if (j == 0 || (j < 0 && !rewrite_plain(text, check, base, t, mine, c, false))) return false;
    urls.insert(urls.end(), std::make_move_iterator(mine.begin()), std::make_move_iterator(mine.end()));
    count.attached += c.attached;
    count.failed += c.failed;
    out = std::move(t);
    return true;
}

json::Value attach_tool_images(const json::Value& root, const PictureCheck& check, JsonStore& store, ToolImageCount* count) {
    const json::Value& msgs = root["messages"];
    if (!msgs.is_array()) return root;
    ToolImageCount local;
    ToolImageCount& c = count ? *count : local;
    std::vector<json::Value> out;
    for (size_t i = 0; i < msgs.size(); ++i) {
        const json::Value& m = msgs[i];
        json::Value edited;
        if (m["role"].as_string() != "tool" || !rewrite_message(m, check, store, c, edited)) {
            if (!out.empty()) out.push_back(m);
            continue;
        }
        if (out.empty()) out.assign(msgs.items().begin(), msgs.items().begin() + static_cast<ptrdiff_t>(i));
        out.push_back(edited);
    }
    if (out.empty()) return root;
    return with_member(store, root, "messages", array_of(store, out));
}

}  // namespace fp4::server
