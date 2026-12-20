// parse.h - the parts of the HTTP server that only look at bytes: finding and parsing a request head and decoding
// the framing of a chunked body. Internal to src/net; kept apart from the sockets so that the tests can throw
// arbitrary bytes at them.
#pragma once

#include "src/net/http.h"

namespace fp4::net::detail {

struct Limits {
    uint32_t max_request_line = 0;
    uint32_t max_header_bytes = 0;
    uint32_t max_headers = 0;
};

// How far the search for the end of a head has come, so that every byte is searched once however the bytes arrive.
struct HeadScan {
    uint32_t pos = 0;         // bytes already searched for a line end
    bool first_line = false;  // the request line is complete
};

// Looks for the blank line that ends a head in data[0, size). Returns the length of the head including that line,
// 0 if more bytes are needed, or minus the HTTP status (400, 414, 431) that the bytes so far deserve.
int find_head_end(const char* data, uint32_t size, const Limits& limits, HeadScan& scan) noexcept;

// What the connection itself needs to know from a head.
struct Head {
    uint64_t content_length = 0;
    uint32_t count = 0;              // fields stored in the headers array
    bool chunked = false;            // Transfer-Encoding: chunked
    bool close = false;              // Connection: close
    bool expect_continue = false;    // Expect: 100-continue
    std::string_view authorization;  // value of the first Authorization field
};

// Parses the head data[0, size) in place (field names are made lower case) into req, head and
// headers[0, limits.max_headers). Returns 0, or the HTTP status that answers the request. Safe for any bytes.
int parse_head(char* data, uint32_t size, const Limits& limits, Request& req, Header* headers, Head& head) noexcept;

enum class Chunk : uint8_t {
    kMore,  // all bytes consumed, the body goes on
    kData,  // payload starts at p: take up to `remaining` bytes, subtract them, call next() again
    kDone,  // the body, with its trailer section, is complete; p is behind it
    kBad,   // not a chunked body
};

// Decodes the framing of a chunked body from bytes as they arrive. It never looks at the payload.
struct ChunkDecoder {
    uint64_t remaining = 0;  // payload bytes of the current chunk that the caller has not taken yet
    uint32_t line = 0;       // length of the current size line, to bound leading zeros and extensions
    uint32_t trailer = 0;    // bytes of trailer fields so far, to bound them
    uint8_t state = 0;
    bool any = false;        // the size line has a digit

    // Consumes framing from [p, end) and advances p.
    Chunk next(const char*& p, const char* end) noexcept;
};

// True if the text may be the value of a header field (visible characters, blanks, tabs, bytes above 127) and is
// at most max bytes long.
bool valid_field_value(std::string_view text, size_t max) noexcept;
// True if the text is a token as HTTP defines it: what a field name or method consists of.
bool valid_token(std::string_view text) noexcept;

}  // namespace fp4::net::detail
