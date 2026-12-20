// common.h - shared pieces of the forward tests: a check counter that prints failures, file reading and the golden
// files of tests/golden/basalt (prompt, output, safe steps, greedy prefix).
#pragma once

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "src/json/json.h"

#ifndef FP4_REPO_DIR
#error FP4_REPO_DIR must be defined
#endif

namespace fp4::ftest {

struct Checks {
    int passed = 0, failed = 0;
    bool expect(bool ok, const char* fmt, ...) {
        if (ok) {
            ++passed;
            return true;
        }
        if (++failed <= 40) {
            std::va_list ap;
            va_start(ap, fmt);
            std::printf("  FAIL ");
            std::vprintf(fmt, ap);
            std::printf("\n");
            va_end(ap);
        }
        return false;
    }
};

inline bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

struct Golden {
    std::string name;
    std::vector<int32_t> prompt, output;
    std::vector<int> safe_pos;
    std::vector<int32_t> safe_ids;
    std::vector<int32_t> basalt_top;   // per step: Basalt's best id (-1 without logprobs)
    int greedy_prefix = -1;
};

inline bool load_golden(const std::string& rel, Golden& g) {
    std::string text;
    if (!read_file(std::string(FP4_REPO_DIR) + "/tests/golden/basalt/" + rel + ".json", text)) return false;
    json::Document d;
    json::ParseOptions po;
    po.max_nodes = 1u << 24;
    if (!d.parse(text, po)) return false;
    const json::Value& r = d.root();
    g.name = rel;
    for (const auto& v : r["prompt"]["token_ids"].items()) g.prompt.push_back(static_cast<int32_t>(v.as_int64()));
    const json::Value& o = r["output"];
    for (const auto& v : o["token_ids"].items()) g.output.push_back(static_cast<int32_t>(v.as_int64()));
    for (const auto& v : o["safe"]["positions"].items()) g.safe_pos.push_back(static_cast<int>(v.as_int64()));
    for (const auto& v : o["safe"]["expected_ids"].items()) g.safe_ids.push_back(static_cast<int32_t>(v.as_int64()));
    for (const auto& v : o["top_ids"].items()) g.basalt_top.push_back(v.size() ? static_cast<int32_t>(v[0].as_int64()) : -1);
    if (const json::Value* gp = o["safe"].find("greedy_prefix"); gp && gp->is_int64()) g.greedy_prefix = static_cast<int>(gp->as_int64());
    return !g.prompt.empty() && !g.output.empty() && g.safe_pos.size() == g.safe_ids.size();
}

}  // namespace fp4::ftest
