// The test strings of docs/nano/10-tokenizer.md section 8 (tools/nano/tekken_tests.json, from the independent
// reference tools/nano/tekken_ref.py): ids and pieces exact, decoding back; the section's single values, the named
// control ids, the long tokens and the two tokens the pre-split never lets through.
#include "src/text/split.h"
#include "tests/text/check.h"
#include "tests/text/mini_json.h"

namespace fp4::text::test {

namespace {

std::vector<TokenId> enc(const Tokenizer& tok, std::string_view s) {
    std::vector<TokenId> v;
    tok.encode(s, v);
    return v;
}

std::string show(const std::vector<TokenId>& ids) {
    std::string s;
    for (const TokenId t : ids) s += (s.empty() ? "" : " ") + std::to_string(t);
    return s;
}

}  // namespace

void test_tekken_goldens(const Tokenizer& tok, const std::string& repo) {
    std::string file;
    Json doc;
    if (!expect(read_all(repo + "/tools/nano/tekken_tests.json", file) && JsonParser(file).parse(doc),
                "cannot read tools/nano/tekken_tests.json"))
        return;
    const Json* cases = doc.get("cases");
    if (!expect(cases && cases->type == Json::kArray && cases->arr.size() == 32, "tekken_tests.json: 32 cases"))
        return;
    int ids_ok = 0, pieces_ok = 0, decode_ok = 0;
    for (std::size_t c = 0; c < cases->arr.size(); ++c) {
        const Json& k = cases->arr[c];
        const std::string& text = k.get("text")->str;
        std::vector<TokenId> want;
        for (const Json& v : k.get("ids")->arr) want.push_back(static_cast<TokenId>(v.num));
        const std::vector<TokenId> got = enc(tok, text);
        ids_ok += expect(got == want, "tekken case %zu: ids %s, want %s", c + 1, show(got).c_str(), show(want).c_str());
        std::vector<std::string> pieces;
        const auto* s = reinterpret_cast<const std::uint8_t*>(text.data());
        detail::Splitter sp;
        for (std::size_t p = 0; p < text.size();) {
            const std::size_t e = sp.next(s, p, text.size());
            pieces.emplace_back(text.substr(p, e - p));
            p = e;
        }
        std::vector<std::string> want_pieces;
        for (const Json& v : k.get("pieces")->arr) want_pieces.push_back(v.str);
        pieces_ok += expect(pieces == want_pieces, "tekken case %zu: %zu pieces, want %zu", c + 1, pieces.size(),
                            want_pieces.size());
        std::string back;
        tok.decode(got, back);
        decode_ok += expect(back == text, "tekken case %zu: decode", c + 1);
    }
    std::printf("tekken_tests.json: %d/32 ids, %d/32 pieces, %d/32 decode exact\n", ids_ok, pieces_ok, decode_ok);

    // section 8's single values and section 2's special-token text
    const struct {
        std::string_view text;
        std::vector<TokenId> ids;
    } singles[] = {
        {" ", {1032}},          {"\n", {1010}},        {"\n\n", {1266}},      {"  ", {1256}},
        {"    ", {1257}},       {"\t", {1009}},        {"A", {1065}},         {"a", {1097}},
        {"\xC3\xA9", {1346}},   {"\xE2\x82\xAC", {2926}}, {"\xF0\x9F\x98\x80", {86012, 1128}}, {" the", {1327}},
        {"The", {2599}},        {"1000000", {1049, 1860, 1860}},
        {"\xD9\xA1\xD9\xA2\xD9\xA3\xD9\xA4", {6706, 69108, 11240}},
        {"[THINK]", {1091, 10339, 46300, 1093}}, {"<s>", {169258, 1062}}, {"[INST]", {1091, 213975, 1093}},
        {"</s>", {1853, 1115, 1062}},
    };
    int singles_ok = 0;
    for (const auto& s : singles)
        singles_ok += expect(enc(tok, s.text) == s.ids, "single value \"%.*s\": %s", static_cast<int>(s.text.size()),
                             s.text.data(), show(enc(tok, s.text)).c_str());
    std::printf("single values of 10-tokenizer.md: %d/%zu exact\n", singles_ok, std::size(singles));

    // the named control ids, the long tokens, the unreachable ones
    const struct {
        TokenId id;
        std::string_view name;
    } named[] = {{1, "<s>"},     {2, "</s>"},     {3, "[INST]"},    {4, "[/INST]"},    {5, "[AVAILABLE_TOOLS]"},
                 {6, "[/AVAILABLE_TOOLS]"},       {7, "[TOOL_RESULTS]"}, {8, "[/TOOL_RESULTS]"}, {9, "[TOOL_CALLS]"},
                 {17, "[SYSTEM_PROMPT]"},         {18, "[/SYSTEM_PROMPT]"}, {32, "[ARGS]"}, {34, "[THINK]"},
                 {35, "[/THINK]"},                {36, "[MODEL_SETTINGS]"}, {37, "[/MODEL_SETTINGS]"}};
    bool names_ok = true;
    for (const auto& n : named) names_ok = names_ok && tok.special_id(n.name) == n.id && tok.token_bytes(n.id) == n.name;
    expect(names_ok, "named control ids");
    expect(tok.max_token_bytes() == 1024 && tok.token_bytes(129398) == std::string(1024, ' ') &&
               enc(tok, std::string(1024, ' ')) == std::vector<TokenId>{129398},
           "the longest token: 1024 spaces, id 129398, a whole piece");
    expect(enc(tok, std::string(1025, ' ') + "x") == std::vector<TokenId>{129398, 1875}, "1025 spaces then x: 1024, \" x\"");
    expect(tok.token_bytes(33621) == "\n/" && tok.token_bytes(13999) == "\n//" && enc(tok, "\n/") != std::vector<TokenId>{33621} &&
               enc(tok, "\n//") != std::vector<TokenId>{13999},
           "ids 33621 \"\\n/\" and 13999 \"\\n//\" are never produced (the pre-split cuts them)");
    expect(tok.base_tokens() == 261144 && tok.special_tokens() == 1000 && tok.vocab_size() == 262144 &&
               tok.token_bytes(1000) == std::string(1, '\0') && tok.token_bytes(1255) == "\xFF",
           "id layout: specials 0..999, byte b at 1000 + b");
    std::printf("ids: 16 named control tokens, 1024-byte token, unreachable tokens, id layout\n");
}

}  // namespace fp4::text::test
