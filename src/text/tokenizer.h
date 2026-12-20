// The Mistral 5 Nano tokenizer (tekken.json, "v15"): byte-pair encoding by the ranks of tekken.json, its hand-written
// pre-split pattern and its 1,000 special tokens (ids 0 .. 999; base token id = rank + 1000). Load once; then encode
// and decode from any number of threads. Rules: docs/nano/10-tokenizer.md; interface and design: src/text/README.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace fp4::text {

using TokenId = std::int32_t;

// The ids the chat format and the engine use, fixed by the model; load() refuses a tekken.json whose special tokens
// have other names at these ids.
namespace tekken {
inline constexpr TokenId kSpecialCount = 1000;    // ids 0 .. 999 are special, the base tokens follow
inline constexpr TokenId kVocab = 262144;         // the output head's rows
inline constexpr TokenId kUnk = 0;
inline constexpr TokenId kBos = 1;                // <s>: first token of every prompt
inline constexpr TokenId kEos = 2;                // </s>: ends every assistant turn, the only stop token
inline constexpr TokenId kInst = 3, kInstEnd = 4;                  // [INST] [/INST]
inline constexpr TokenId kTools = 5, kToolsEnd = 6;                // [AVAILABLE_TOOLS] [/AVAILABLE_TOOLS]
inline constexpr TokenId kToolResults = 7, kToolResultsEnd = 8;    // [TOOL_RESULTS] [/TOOL_RESULTS]
inline constexpr TokenId kToolCalls = 9;                           // [TOOL_CALLS]
inline constexpr TokenId kImg = 10, kPad = 11, kImgBreak = 12, kImgEnd = 13;
inline constexpr TokenId kSystem = 17, kSystemEnd = 18;            // [SYSTEM_PROMPT] [/SYSTEM_PROMPT]
inline constexpr TokenId kArgs = 32;                               // [ARGS]
inline constexpr TokenId kCallId = 33;                             // [CALL_ID] (not written by v15)
inline constexpr TokenId kThink = 34, kThinkEnd = 35;              // [THINK] [/THINK]
inline constexpr TokenId kSettings = 36, kSettingsEnd = 37;        // [MODEL_SETTINGS] [/MODEL_SETTINGS]
}  // namespace tekken

class Tokenizer {
public:
    // Reads <model_dir>/tekken.json. False, with the reason in *error, if the file is missing or not exactly the
    // tokenizer this code is written for (version v15, 262,144 ids, 1,000 specials, the pre-split pattern of
    // 10-tokenizer.md byte for byte, bytes 0..255 at ranks 0..255, unique tokens and names, the named control ids).
    bool load(std::string_view model_dir, std::string* error);

    // Appends the token ids of `text`. Special-token text is ordinary text here (how mistral-common reads every
    // string: "[INST]" is three ordinary tokens). Never adds BOS or EOS. Invalid UTF-8: each maximal invalid subpart
    // is read as U+FFFD, as Python's bytes.decode("utf-8", "replace") does. Any byte sequence is accepted.
    void encode(std::string_view text, std::vector<TokenId>& out) const;

    // As encode(), but the literal name of a special token ("[INST]", "</s>", "<SPECIAL_42>") becomes that token. The
    // text between two special tokens is encoded as if it were the whole text. Not part of Mistral's format (it never
    // reads specials from text): for raw prompts, tools and fixed strings the server writes itself.
    void encode_with_special(std::string_view text, std::vector<TokenId>& out) const;

    // The id of a special token by its name ("[THINK]"), or -1.
    TokenId special_id(std::string_view name) const;
    bool is_special(TokenId id) const { return id >= 0 && id < tekken::kSpecialCount; }

    // The bytes of a base token (not always valid UTF-8 on their own) or the name of a special token. Empty for an id
    // outside the vocabulary.
    std::string_view token_bytes(TokenId id) const {
        if (static_cast<std::uint32_t>(id) >= static_cast<std::uint32_t>(vocab_size_)) return {};
        return {blob_.data() + offset_[id], offset_[id + 1] - offset_[id]};
    }

    // Appends the bytes of all ids (special tokens as their names: mistral-common's KEEP policy). False if an id was
    // outside the vocabulary (it adds nothing). The result may be invalid UTF-8 where the ids split a character;
    // Utf8Stream makes text of it.
    bool decode(std::span<const TokenId> ids, std::string& out) const;

    TokenId base_tokens() const { return base_tokens_; }       // 261144: ids 1000 .. 262143 are byte strings
    TokenId special_tokens() const { return tekken::kSpecialCount; }   // 1000: ids 0 .. 999 are special
    TokenId vocab_size() const { return vocab_size_; }         // 262144
    std::size_t max_token_bytes() const { return max_len_; }   // 1024

private:
    struct Slot {
        std::uint32_t tag;   // low 32 bits of the hash
        std::uint32_t info;  // id | length << 18 (ids < 2^18, lengths < 2^14); 0 = empty (no base token has id 0)
    };
    static constexpr unsigned kIdBits = 18;
    static constexpr std::uint32_t kIdMask = (1u << kIdBits) - 1;

    TokenId lookup(const std::uint8_t* p, std::size_t n) const;   // id of exactly these bytes, or -1
    TokenId lookup_hashed(const std::uint8_t* p, std::size_t n, std::uint64_t hash) const;
    void encode_valid(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const;
    void encode_piece(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const;
    void merge_short(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const;
    void merge_long(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const;
    void encode_specials(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const;

    // Ids stand in for ranks everywhere (id = rank + 1000 keeps their order), so merging never adds the offset.
    std::vector<char> blob_;               // bytes of every token, by id (special tokens: their names)
    std::vector<std::uint32_t> offset_;    // vocab_size_ + 1 offsets into blob_
    std::vector<Slot> slots_;              // bytes -> id, open addressing
    std::uint32_t slot_mask_ = 0;
    std::vector<TokenId> special_slots_;   // name -> special id, open addressing, -1 = empty
    TokenId byte_id_[256] = {};            // 1000 + b
    TokenId base_tokens_ = 0, vocab_size_ = 0;
    std::size_t max_len_ = 0;              // longest base token in bytes
    std::size_t special_min_ = 0, special_max_ = 0;  // shortest and longest special-token name
};

// Turns a stream of token ids into UTF-8 text pieces: holds back the bytes of a character that is not complete yet,
// and writes U+FFFD for bytes that cannot become a valid character (the same replacements as Python's
// bytes.decode("utf-8", "replace") of all the bytes at once). Everything it appends is valid UTF-8.
class Utf8Stream {
public:
    explicit Utf8Stream(const Tokenizer& tokenizer) : tok_(&tokenizer) {}
    // Appends what token `id` completes (special tokens as their names; an id outside the vocabulary adds nothing).
    void push(TokenId id, std::string& out) { push_bytes(tok_->token_bytes(id), out); }
    void push_bytes(std::string_view bytes, std::string& out);
    // End of the stream: an unfinished character becomes U+FFFD.
    void finish(std::string& out);
    std::size_t pending() const { return pending_len_; }   // bytes held back (0 to 3)

private:
    const Tokenizer* tok_;
    std::uint8_t pending_[4] = {};
    std::size_t pending_len_ = 0;
};

}  // namespace fp4::text
