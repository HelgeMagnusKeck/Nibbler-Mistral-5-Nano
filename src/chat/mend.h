// mend.h - tool-call arguments that are no JSON because of a misplaced backslash: in a long string (a whole file) the
// model now and then writes a quote without its backslash, or a backslash before the quote that ends the string or key.
// The parser asks once, when the call is over, with the whole text. A wrong mend would hand the client a call it can
// run with a cut or changed text, which is worse than the broken call it refuses: what is in doubt stays as written.
#pragma once

#include <string>
#include <string_view>

#include "src/json/json.h"

namespace fp4::chat {

// Whether a tool's `parameters` (its JSON schema) name its parameters. Only calls to such tools are mended: the names
// tell a `"key":` that follows the end of a string from one that belongs to a JSON text inside the string.
bool lists_parameters(const json::Value& parameters) noexcept;

// `text`: a complete call's arguments, white space at both ends removed, that are no JSON. True: `out` is the one
// reading of them as JSON, the text with backslashes added or taken away and nothing else changed. False: there is
// none, or more than one is possible. Linear in the text.
bool mend_quotes(std::string_view text, const json::Value& parameters, std::string& out);

}  // namespace fp4::chat
