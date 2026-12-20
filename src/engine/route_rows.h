// route_rows.h - which window rows of a decode round belong to which token for the model view (engine_api.h
// RouteRecord, GET /api/routes): the rows that were kept, each with the token it processed. Pure host code on
// WindowIn / WindowOut, so tests/engine checks it without a GPU.
#pragma once

#include <algorithm>
#include <cstdint>

#include "src/engine/core.h"

namespace fp4::engine {

// A decode round runs a slot's rows [anchor, d_1, .., d_{W-1}] (then its leaves) from window row row0 on; row j
// processes the token at the slot's position p + j, and the experts it routed to produced the logits that chose the
// token at p + j + 1. Kept rows: the first o.keep of the chain, except that a kept leaf (o.taken > 0, keep 2)
// replaces row 1: the leaf's own row (after the chain) processed the leaf token, which is t_0. Rows past the cut were
// computed for drafts that were refused: no token of the request went through them.
//
// delivered: tokens the request got this round (Round::tokens.size()). Row j >= 1 processes t_{j-1}, so only rows
// j <= delivered belong to delivered tokens (the host cut of stop ids beyond kMaxStopIds can deliver fewer than keep).
// Writes up to kMaxWindow (window row, token) pairs; returns how many.
inline int route_rows(const WindowIn& in, const WindowOut& o, int row0, int delivered, int* rows, int32_t* tokens) {
    const int W = static_cast<int>(in.tokens.size());
    const int keep = std::min({o.keep, W, delivered + 1, kMaxWindow});
    int n = 0;
    for (int j = 0; j < keep; ++j) {
        if (j == 1 && o.taken > 0 && o.taken <= static_cast<int>(in.leaves.size())) {
            rows[n] = row0 + W + o.taken - 1;
            tokens[n] = in.leaves[static_cast<size_t>(o.taken) - 1];
        } else {
            rows[n] = row0 + j;
            tokens[n] = in.tokens[static_cast<size_t>(j)];
        }
        ++n;
    }
    return n;
}

}  // namespace fp4::engine
