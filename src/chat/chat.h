// chat.h - Mistral 5 Nano's chat format (tekken v15): from an OpenAI-style chat request (a parsed JSON tree) to the
// exact prompt token ids, segment by segment as mistral-common's InstructTokenizerV15 cuts them (every text on its own,
// control tokens by id). The reply side (reading what the model writes) is in parser.h. Rules: docs/nano/11-chat.md;
// interface and the choices made here: src/chat/README.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/json/json.h"
#include "src/text/tokenizer.h"

namespace fp4::chat {

using text::TokenId;

// The thinking levels a client can ask for, every spelling mapped onto these (README). The model knows three, sent as
// the settings' reasoning_effort: off and low -> "low", high -> "high", xhigh -> "max". There is no "off" in the
// format: the model may think at every level.
enum class Effort : uint8_t { off, low, high, xhigh };
// The model's word for a level: "low", "high" or "max".
std::string_view effort_name(Effort e) noexcept;

// The server's wrap-up (S14 2.8), written after the model's last thinking token when the thinking reaches its budget
// and followed by [/THINK]; the model's text before it is tokenized on its own, the wrap-up as a text of its own. A
// past reply's reasoning that ends with it is rendered as those two texts, so a client that sends the reply back
// unchanged gets the ids the model saw: as one text, "." and "\n\n" re-tokenize to one id (".\n\n", 1369 instead of
// 1046 1266), and the conversation cache missed from there (2026-12-21). No first character avoids that: tekken's
// pre-split joins every kind of character with something that can stand before it.
inline constexpr std::string_view kWrapUpText = "\n\nI have thought about this long enough; time to give my answer.";

enum class Role : uint8_t { system, user, assistant, tool };

enum class ToolChoice : uint8_t { automatic, none, required, named };

// A tool the request offers: its name and its function object ({"name", "description", "parameters"}), a view into
// the request's tree.
struct ToolSpec {
    std::string_view name;
    json::Value function;
};

// One rendered turn. `message` is the index in the request's messages (the first of a merged run), or kServerTurn.
struct Turn {
    int32_t message = 0;
    Role role = Role::system;
    uint32_t token_begin = 0, token_end = 0;
};
inline constexpr int32_t kServerTurn = -1;        // what the encoder writes itself: <s>; tools and settings
inline constexpr int32_t kGenerationPrompt = -2;  // not used by this format (the prompt simply ends)

// One segment: tokenized on its own, so no token spans two segments. `special`: one control token (its name is the
// segment's text); otherwise text of the client or the encoder, in which control-token names are ordinary text.
struct Segment {
    uint32_t token_begin = 0, token_end = 0;
    uint32_t text_begin = 0, text_end = 0;   // bytes of Prompt::text (counted also when the text is not kept)
    bool special = false;
};

// Images and videos: not served by this format yet (the encoder refuses image parts), so Prompt::media stays empty.
// Kept for the server's vision path (media.h).
enum class MediaKind : uint8_t { image, video };
struct Media {
    MediaKind kind = MediaKind::image;
    uint32_t message = 0, part = 0;
    uint32_t token = 0;
    json::Value value;   // the content part as the client sent it
};

struct Prompt {
    Prompt();
    ~Prompt();
    Prompt(Prompt&&) noexcept;
    Prompt& operator=(Prompt&&) noexcept;

    std::vector<TokenId> ids;
    std::vector<Turn> turns;
    std::vector<Segment> segments;
    std::vector<Media> media;
    std::vector<ToolSpec> tools;        // the tools offered to the model (none with tool_choice "none")
    std::string text;                   // the prompt as text, if EncodeOptions::want_text
    Effort effort = Effort::high;
    // The prompt ends inside an open thinking block: never in this format. The model opens [THINK] itself (or not, at
    // any effort), so a thinking budget starts counting at id 34 (text::tekken::kThink), not at the first token.
    bool thinking() const noexcept { return false; }
    bool preserve_thinking = true;      // always: past thinking is never dropped
    ToolChoice tool_choice = ToolChoice::automatic;
    std::string_view forced_tool;       // ToolChoice::named, or required with exactly one tool
    uint32_t cached_bytes = 0;          // bytes of client text whose ids came from the segment cache

    struct Scratch;                     // reused between calls: no allocation once warm
    std::unique_ptr<Scratch> scratch;
};

struct EncoderOptions {
    Effort default_effort = Effort::high;   // when a request says nothing about thinking (tekken.json: "high")
    bool late_system_as_user = false;       // no effect: v15 keeps every system message as a system turn, in place
    size_t cache_bytes = size_t{256} << 20;  // budget of the segment cache: text plus ids
    size_t cache_min_bytes = 256;            // shorter client segments are tokenized every time
};

struct EncodeOptions {
    bool want_text = false;             // fill Prompt::text (for /apply-template and tests)
    bool add_generation_prompt = true;  // no effect: the format has no assistant header, the prompt simply ends
};

struct CacheStats {
    uint64_t hits = 0, misses = 0, entries = 0, bytes = 0, evictions = 0;
};

class Encoder {
public:
    // `tok` must outlive the encoder.
    explicit Encoder(const text::Tokenizer& tok, const EncoderOptions& options = {});
    ~Encoder();
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    // The prompt of a chat request (`request`: the root object of the body). False, with a sentence for the client
    // (an HTTP 400) in *error, if the request cannot be rendered. Views in `out` (tools) point into the request's
    // tree. Thread-safe: any number of threads may encode at once, each with its own Prompt.
    bool encode(const json::Value& request, Prompt& out, std::string* error, const EncodeOptions& options = {}) const;

    // The opening of a call the server forces (tool_choice required or named), as text with control-token names:
    // "[TOOL_CALLS]name[ARGS]" (an empty name: "[TOOL_CALLS]", a call to any tool). Tokenizer::encode_with_special
    // makes the ids [9] + text(name) + [32]; the parser must be fed them as if the model had written them.
    static std::string forced_opening(std::string_view name);
    // The same as ids.
    static void forced_opening_ids(const text::Tokenizer& tok, std::string_view name, std::vector<TokenId>& out);

    CacheStats cache_stats() const;
    void clear_cache();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::chat
