// monitor.cpp - the request monitor and the /metrics counters of monitor.h, in Basalt's field names and order.
#include "src/server/monitor.h"

#include <algorithm>
#include <memory>
#include <string>

#include "src/server/util.h"

namespace fp4::server {

void LimitedText::add(std::string_view piece, size_t limit) {
    if (cut || piece.empty()) return;
    for (size_t i = 0; i < piece.size(); ++i) {
        const bool lead = (static_cast<unsigned char>(piece[i]) & 0xC0) != 0x80;
        if (lead) {
            if (chars == limit) {
                cut = true;
                text.append(piece.data(), i);
                return;
            }
            ++chars;
        }
    }
    text += piece;
}

std::shared_ptr<MonitorRecord> Monitor::open(std::string_view path, double started_at) {
    auto r = std::make_shared<MonitorRecord>();
    r->id = random_hex(12);
    r->path = path;
    r->started_at = started_at;
    std::lock_guard lock(mu_);
    records_.push_front(r);
    // Beyond the capacity the oldest finished records go; running ones stay listed.
    while (records_.size() > kMonitorRecords) {
        bool dropped = false;
        for (auto it = records_.end(); it != records_.begin();) {
            --it;
            std::lock_guard rl((*it)->mu);
            if ((*it)->finished_at >= 0) {
                records_.erase(it);
                dropped = true;
                break;
            }
        }
        if (!dropped) break;
    }
    return r;
}

namespace {

// Every field of a record but input, output, reasoning, response, tools and tool_calls (the list's rows).
void head_fields(JsonOut& j, const MonitorRecord& r) {
    j.kv("id", r.id).kv("path", r.path).kv("model", r.model).kv_num("started_at", r.started_at);
    if (r.finished_at >= 0)
        j.kv_num("finished_at", r.finished_at);
    else
        j.kv_null("finished_at");
    j.kv("state", r.state).kv_bool("stream", r.stream).key("response_format").raw(r.response_format);
}

void tail_fields(JsonOut& j, const MonitorRecord& r) {
    if (r.error.empty())
        j.kv_null("error");
    else
        j.key("error").obj().kv("message", r.error).end_obj();
    if (r.http_status)
        j.kv_int("http_status", r.http_status);
    else
        j.kv_null("http_status");
    j.key("usage").raw(r.usage).key("timings").raw(r.timings);
    if (r.finished_at >= 0)
        j.kv_num("wallclock_s", round_to(r.finished_at - r.started_at, 3));
    else
        j.kv_null("wallclock_s");
    if (r.first_token_s >= 0)
        j.kv_num("first_token_s", round_to(r.first_token_s, 3));
    else
        j.kv_null("first_token_s");
    if (r.has_seed)
        j.key("seed").raw(std::to_string(r.seed));
    else
        j.kv_null("seed");
}

}  // namespace

std::string Monitor::list_json() const {
    std::string s;
    JsonOut j(s);
    j.obj().key("requests").arr();
    size_t in_flight = 0;
    std::lock_guard lock(mu_);
    for (const auto& rp : records_) {
        const MonitorRecord& r = *rp;
        std::lock_guard rl(rp->mu);
        if (r.finished_at < 0) ++in_flight;
        j.obj();
        head_fields(j, r);
        j.kv_bool("input_truncated", r.input.cut)
            .kv_bool("output_truncated", r.output.cut)
            .kv_bool("reasoning_truncated", r.reasoning.cut)
            .kv_bool("response_truncated", r.response.cut)
            .kv_bool("tool_calls_truncated", r.calls_cut);
        tail_fields(j, r);
        j.end_obj();
    }
    j.end_arr().kv_int("in_flight", static_cast<int64_t>(in_flight)).kv_int("capacity", kMonitorRecords).end_obj();
    return s;
}

bool Monitor::detail_json(std::string_view id, std::string& out) const {
    std::shared_ptr<MonitorRecord> rp;
    {
        std::lock_guard lock(mu_);
        for (const auto& r : records_)
            if (r->id == id) {
                rp = r;
                break;
            }
    }
    if (!rp) return false;
    const MonitorRecord& r = *rp;
    std::lock_guard rl(rp->mu);
    JsonOut j(out);
    j.obj();
    head_fields(j, r);
    j.kv("input", r.input.text).kv_bool("input_truncated", r.input.cut);
    j.kv("output", r.output.text).kv_bool("output_truncated", r.output.cut);
    j.kv("reasoning", r.reasoning.text).kv_bool("reasoning_truncated", r.reasoning.cut);
    j.kv("response", r.response.text).kv_bool("response_truncated", r.response.cut);
    j.key("tools").raw(r.tools);
    j.key("tool_calls").arr();
    for (const auto& c : r.calls) j.obj().kv("id", c.id).kv("name", c.name).kv("arguments", c.arguments.text).end_obj();
    j.end_arr().kv_bool("tool_calls_truncated", r.calls_cut);
    tail_fields(j, r);
    j.end_obj();
    return true;
}

size_t Monitor::clear() {
    std::lock_guard lock(mu_);
    size_t running = 0;
    for (auto it = records_.begin(); it != records_.end();) {
        bool done;
        {
            std::lock_guard rl((*it)->mu);
            done = (*it)->finished_at >= 0;
        }
        if (done) {
            it = records_.erase(it);
        } else {
            ++running;
            ++it;
        }
    }
    return running;
}

std::vector<std::shared_ptr<MonitorRecord>> Monitor::snapshot() const {
    std::lock_guard lock(mu_);
    return {records_.begin(), records_.end()};
}

Metrics::Metrics(double since) : since_(static_cast<int64_t>(since)) {}

void Metrics::add(const FinishedRequest& r) {
    std::lock_guard lock(mu_);
    last_.push_front(r);
    if (last_.size() > 12) last_.pop_back();
    ++requests_;
    prompt_ += r.prompt_tokens;
    reused_ += r.reused;
    written_ += r.output_tokens;
    prompt_ms_ += r.prompt_ms;
    decode_ms_ += r.decode_ms;
}

std::string Metrics::json(std::string_view engine) const {
    std::string s;
    JsonOut j(s);
    std::lock_guard lock(mu_);
    j.obj().key("requests").arr();
    for (const FinishedRequest& r : last_) {
        j.obj().kv("id", r.id).kv("path", r.path);
        if (r.slot >= 0)
            j.kv_int("slot", r.slot);
        else
            j.kv_null("slot");
        j.kv_num("time", r.time).kv_num("duration_s", round_to(r.duration_s, 3)).kv("finish", r.finish);
        j.kv_int("prompt_tokens", r.prompt_tokens).kv_int("reused", r.reused).kv_int("output_tokens", r.output_tokens);
        j.kv_num("prompt_ms", round_to(r.prompt_ms, 1));
        if (r.decode_tok_s >= 0)
            j.kv_num("decode_tok_s", round_to(r.decode_tok_s, 1));
        else
            j.kv_null("decode_tok_s");   // as Basalt: no rate rather than a made-up one
        j.kv_null("hit_rate").kv_null("pcie_share").kv_null("ssd_share");
        j.kv_int("drafts_offered", r.drafts_offered).kv_int("drafts_accepted", r.drafts_accepted);
        if (r.ttft_s >= 0)
            j.kv_num("ttft_s", round_to(r.ttft_s, 3));
        else
            j.kv_null("ttft_s");
        j.kv_num("draft_len", round_to(r.draft_len, 2)).end_obj();
    }
    j.end_arr();
    j.key("totals").obj().kv_int("since", since_).kv_int("requests", requests_).kv_int("prompt", prompt_);
    j.kv_int("reused", reused_).kv_int("written", written_).kv_num("prompt_ms", prompt_ms_).kv_num("decode_ms", decode_ms_);
    j.kv_int("cost_input_per_million", 0).kv_int("cost_output_per_million", 0);
    j.kv_int("cost_cache_write_per_million", 0).kv_int("cost_cache_hit_per_million", 0).kv_num("cost_usd", 0.0);
    j.end_obj();
    if (!engine.empty()) j.key("engine").raw(engine);
    j.end_obj();
    return s;
}

// ------------------------------------------------------------------------------------------------ the input's form

namespace {

constexpr size_t kElideMin = 512;   // shorter strings stay as they are

bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        const char c = s[i] >= 'A' && s[i] <= 'Z' ? static_cast<char>(s[i] - 'A' + 'a') : s[i];
        if (c != prefix[i]) return false;
    }
    return true;
}

bool long_data(std::string_view s) { return s.size() >= kElideMin && starts_with_ci(s, "data:"); }

bool needs_elide(const json::Value& v, int depth) {
    if (depth > 64) return false;
    if (v.is_string()) return long_data(v.as_string());
    if (v.is_array()) {
        for (const json::Value& x : v.items())
            if (needs_elide(x, depth + 1)) return true;
        return false;
    }
    if (!v.is_object()) return false;
    const bool b64 = v["type"].as_string() == "base64";
    for (const json::Member& m : v.members()) {
        if (b64 && m.key == "data" && m.value.as_string().size() >= kElideMin) return true;
        if (needs_elide(m.value, depth + 1)) return true;
    }
    return false;
}

json::Value elide_copy(const json::Value& v, JsonStore& st, int depth, bool b64_data) {
    if (depth > 64) return v;
    if (v.is_string()) {
        const std::string_view s = v.as_string();
        if (b64_data && s.size() >= kElideMin) {
            st.strings.push_back(std::make_unique<std::string>("(" + std::to_string(s.size()) + " characters of base64)"));
            return json::Value::string(*st.strings.back());
        }
        if (!long_data(s)) return v;
        const size_t comma = s.find(',');
        const std::string_view head = s.substr(0, std::min<size_t>(comma == std::string_view::npos ? 5 : comma + 1, 120));
        st.strings.push_back(std::make_unique<std::string>(std::string(head) + "... (" + std::to_string(s.size()) + " characters)"));
        return json::Value::string(*st.strings.back());
    }
    if (v.is_array()) {
        const size_t n = v.size();
        st.arrays.push_back(std::make_unique<json::Value[]>(n));
        json::Value* a = st.arrays.back().get();
        for (size_t i = 0; i < n; ++i) a[i] = elide_copy(v[i], st, depth + 1, false);
        return json::Value::array(std::span<const json::Value>(a, n));
    }
    if (v.is_object()) {
        const size_t n = v.size();
        const bool b64 = v["type"].as_string() == "base64";
        st.objects.push_back(std::make_unique<json::Member[]>(n));
        json::Member* o = st.objects.back().get();
        size_t i = 0;
        for (const json::Member& m : v.members()) {
            o[i].key = m.key;
            o[i].value = elide_copy(m.value, st, depth + 1, b64 && m.key == "data");
            ++i;
        }
        return json::Value::object(std::span<const json::Member>(o, n));
    }
    return v;
}

}  // namespace

json::Value elide_media(const json::Value& v, JsonStore& store) {
    if (!needs_elide(v, 0)) return v;
    return elide_copy(v, store, 0, false);
}

}  // namespace fp4::server
