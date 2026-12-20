// result.h - the error type the engine's components return across their borders: one English sentence, no
// exceptions. Header-only and standard library only, so every component (fp4_model too) can use it without linking.
#pragma once

#include <expected>
#include <format>
#include <string>
#include <utility>

namespace fp4 {

struct Error {
    std::string message;
};

template <class T = void>
using Result = std::expected<T, Error>;

// return fail("tensor {} has {} bytes, expected {}", name, got, want);
template <class... A>
[[nodiscard]] std::unexpected<Error> fail(std::format_string<A...> fmt, A&&... args) {
    return std::unexpected<Error>(Error{std::format(fmt, std::forward<A>(args)...)});
}

// Adds context in front of an error that is passed on: "loading the head: <inner message>".
[[nodiscard]] inline std::unexpected<Error> fail_with(std::string_view context, const Error& inner) {
    return std::unexpected<Error>(Error{std::string(context) + ": " + inner.message});
}

}  // namespace fp4

// Passes an error of `expr` (a Result) on to the caller; the value, if any, is dropped.
#define FP4_TRY(expr)                                                       \
    do {                                                                    \
        if (auto fp4_try_r_ = (expr); !fp4_try_r_)                          \
            return std::unexpected<::fp4::Error>(std::move(fp4_try_r_.error())); \
    } while (0)
