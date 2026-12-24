// read_ahead.h - lever 53 (README "Read ahead"): which finished reply the engine reads again while it idles, and the
// ids it reads: the reply in the form a client that drops the thinking sends it back. Host only and without state, so
// tests/nano/ahead_test.cpp checks it on the CPU.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/text/tokenizer.h"

namespace fp4::nano {

// The content of a reply worth reading ahead, as [begin, end) of `written` (the ids the request wrote: the last one the
// end id that stopped it, or with `cut` the last of max_tokens, all of them the reply the client got); begin == end:
// none. A client that drops the thinking, or sends only the content (the model
// writes a short thinking block even with thinking off), renders the reply as its content and </s> (src/chat render),
// while the slot holds it with its thinking: that client's next turn resumes from the tail snapshot before the reply
// and reads the whole answer again. Worth it when the prompt holds no [THINK] (a client that sends past replies back
// with their thinking continues the slot's own state, which the read ahead leaves alone) and the reply is one thinking
// block that the model opened at its start (or the request started inside it: think_open), closed by [/THINK], then at
// least `min` ids of content with no control id up to the end id: no tool call (an agent's next request, the tool's
// result, comes before a read ahead could end), no second thinking block. A reply without thinking needs none: the
// slot's own state holds it as the client sends it back.
struct AheadSpan {
    int begin = 0, end = 0;
};
inline AheadSpan ahead_content(std::span<const int32_t> prompt, std::span<const int32_t> written, std::span<const int32_t> end_ids,
                               bool cut, bool think_open, int min) {
    namespace tk = text::tekken;
    const AheadSpan none;
    const int n = static_cast<int>(written.size());
    if (n < 2 || min < 1) return none;
    bool ended = cut;
    for (const int32_t e : end_ids) ended = ended || written[static_cast<size_t>(n - 1)] == e;
    if (!ended) return none;
    for (const int32_t id : prompt)
        if (id == tk::kThink) return none;
    const int last = cut ? n : n - 1;   // the reply's ids end here (the end id is not content)
    int k = 0;
    if (!think_open) {
        if (written[0] != tk::kThink) return none;
        k = 1;
    }
    while (k < last && written[static_cast<size_t>(k)] != tk::kThinkEnd) {
        const int32_t id = written[static_cast<size_t>(k)];
        if (id == tk::kThink || id == tk::kToolCalls || id == tk::kArgs || id == tk::kEos) return none;
        ++k;
    }
    if (k >= last) return none;   // the thinking never closed
    const int begin = k + 1, end = last;
    for (int x = begin; x < end; ++x)
        if (written[static_cast<size_t>(x)] < tk::kSpecialCount) return none;
    if (end - begin < min) return none;
    return {begin, end};
}

// Whether the prompt holds an earlier reply (its </s>; <s> is id 1). With ahead_content's rule (no [THINK] in the
// prompt) that client sends replies back without their thinking, so the reply as written in its slot is what it never
// sends: the read ahead may take that slot itself instead of another (engine.cpp ahead_target).
inline bool holds_reply(std::span<const int32_t> prompt) {
    for (const int32_t id : prompt)
        if (id == text::tekken::kEos) return true;
    return false;
}

// Whether `s` is valid UTF-8 (no overlong forms, no surrogates, at most U+10FFFF).
inline bool valid_utf8(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        int len = 0;
        uint32_t cp = 0;
        if (c < 0x80) len = 1, cp = c;
        else if ((c & 0xE0) == 0xC0) len = 2, cp = c & 0x1F;
        else if ((c & 0xF0) == 0xE0) len = 3, cp = c & 0x0F;
        else if ((c & 0xF8) == 0xF0) len = 4, cp = c & 0x07;
        else return false;
        if (i + static_cast<size_t>(len) > s.size()) return false;
        for (int k = 1; k < len; ++k) {
            const unsigned char d = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
            if ((d & 0xC0) != 0x80) return false;
            cp = cp << 6 | (d & 0x3F);
        }
        if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) || cp > 0x10FFFF ||
            (cp >= 0xD800 && cp <= 0xDFFF))
            return false;
        i += static_cast<size_t>(len);
    }
    return true;
}

// The ids the read ahead appends to the prompt (into out, cleared first): the content as the chat format renders an
// earlier reply - its text tokenized on its own (src/chat encodes every text by itself, so content ids that are not
// the tokenizer's own form come back in that form) - then </s>. The parser hands the client exactly the content ids'
// bytes as text; false when they are not valid UTF-8 (the parser and the encoder would each replace bytes: not worth
// matching). tok null (tests without a tokenizer): the ids as written.
inline bool ahead_form(const text::Tokenizer* tok, std::span<const int32_t> content, std::vector<int32_t>& out) {
    out.clear();
    if (!tok) {
        out.assign(content.begin(), content.end());
    } else {
        std::string text;
        if (!tok->decode(content, text) || !valid_utf8(text)) return false;
        tok->encode(text, out);
    }
    out.push_back(text::tekken::kEos);
    return true;
}

}  // namespace fp4::nano
