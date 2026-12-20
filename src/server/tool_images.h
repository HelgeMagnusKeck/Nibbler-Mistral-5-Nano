// tool_images.h - pictures that reached the server as text in a tool result: a client's own fetch tool (Cline's
// fetch_web_content) downloads a link and decodes the body as UTF-8, so a picture arrives as replacement characters
// the model cannot see. Such a result keeps its header lines, its body becomes a one-line note, and the picture
// follows the message as an image part with its URL, which the vision path then fetches like any image URL.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/json/json.h"
#include "src/server/util.h"

namespace fp4::server {

// What the server makes of one picture URL: empty when the picture can be shown, else why not (a sentence).
using PictureCheck = std::function<std::string(std::string_view url)>;

struct ToolImageCount {
    size_t attached = 0;   // pictures that follow their result as image parts
    size_t failed = 0;     // pictures `check` refused: the note says why
};

// One tool result's text rewritten. A picture result is a line "URL: http(s)://...", then a line
// "Content-Type: image/<x>" (not image/svg+xml: that is text, readable as it is), maybe more header lines (Size),
// then a line "--- Content ---" (or an empty line) and the body: the body becomes a note in brackets. The text is
// either the JSON the AI SDK sends for a tool's output ([{"query": url, "result": text}, ...], each result's text
// edited inside its JSON string, the rest byte for byte as sent) or plain text with one or more such results (a body
// ends where the next "URL:" / "Content-Type:" pair begins). Pictures are numbered from `first_number` in order; the
// URLs of those `check` accepted are appended to `urls`. False, with `out` untouched, when the text has no picture
// result.
bool rewrite_tool_text(std::string_view text, const PictureCheck& check, size_t first_number, std::string& out,
                       std::vector<std::string>& urls, ToolImageCount& count);

// The chat request `root` with every role "tool" message rewritten as above: its text (a string, or each text part)
// rewritten, and one image_url part per accepted picture after the message's last part. `root` itself when no tool
// message has a picture result; else a copy whose new parts live in `store`. Deterministic: the same request and the
// same answers of `check` give the same tree.
json::Value attach_tool_images(const json::Value& root, const PictureCheck& check, JsonStore& store,
                               ToolImageCount* count = nullptr);

}  // namespace fp4::server
