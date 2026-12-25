// fake_engine.cpp - the FakeEngine of fake_engine.h. One launch thread, as the real engine has: it admits queued
// requests into free rows, reads prompts at prompt_tok_s, delivers tokens_per_round ids per round, latches cancel
// flags at the start of a round and publishes a snapshot after each round. Replies are planned in submit() on the
// caller's thread, so the launch thread only copies ids. Replies are in Mistral 5 Nano's form (11-chat.md 6.1):
// [THINK] reasoning [/THINK], then text or [TOOL_CALLS]name[ARGS]{json}, then </s>.
#include "src/server/fake_engine.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include "src/json/json.h"
#include "src/server/routes.h"
#include "src/server/util.h"

namespace fp4::server {

namespace {

constexpr int32_t kEos = text::tekken::kEos;
constexpr int32_t kThink = text::tekken::kThink;
constexpr int32_t kThinkEnd = text::tekken::kThinkEnd;
constexpr int32_t kInstEnd = text::tekken::kInstEnd;
constexpr int32_t kToolResultsEnd = text::tekken::kToolResultsEnd;
constexpr int32_t kToolCalls = text::tekken::kToolCalls;
constexpr int32_t kArgs = text::tekken::kArgs;

struct Job {
    SlotId id = 0;
    Sink* sink = nullptr;
    std::vector<int32_t> prompt;
    int32_t max_tokens = 0;
    std::vector<int32_t> stop_ids;
    int32_t top_logprobs = -1;
    std::string salt;   // RequestSpec::cache_salt: the cache matches only conversations with the same one
    bool cache = true;  // RequestSpec::cache_prompt: false matches nothing and is not kept, as the real engine
    std::vector<int32_t> prediction;   // RequestSpec::prediction: its "kept drafts" are the reply's prefix it matches
    // RequestSpec::one_call as the real engine honours it: a [TOOL_CALLS] in a call's arguments ends the request as a
    // stop id, and is not kept in the cached conversation (never fed); RequestSpec::think_calls for CallPlace and the
    // thinking's end; RequestSpec::text_call for the calls that go out as text (lever 70)
    bool one_call = false, stopped_at_call = false, think_calls = true;
    CallTrack place;
    TextCall text_call;

    // RequestSpec::think, copied when the engine honours it.
    bool watch = false;      // ThinkControl::thinking: the thinking is watched from the model's [THINK] on
    CallTrack think;         // where the planned reply stands: thinking between a [THINK] and its [/THINK] (lever 70:
                             // back there after a call in it that went out as text)
    bool spent = false;      // the budget's wrap-up was written
    int32_t budget = 0, loop_tokens = 0;
    std::vector<int32_t> wrap, close;
    int64_t thought = 0, run_n = 0;
    int32_t run_id = -1;
    std::deque<int32_t> inject;   // ids the engine writes on its own, delivered before the next planned one

    // The reply: head, then cycle_tokens ids taken round-robin from cycle, then the end token if end_after.
    std::vector<int32_t> head;
    std::vector<TokenInfo> head_info;
    std::vector<int32_t> cycle;
    int64_t cycle_tokens = 0;
    bool end_after = true;
    int64_t fail_after = -1;

    int32_t slot = -1;
    int32_t cached = 0;
    CacheDivergence divergence;   // lever 47, as the real engine's ConvCache::find
    double processed = 0;
    bool decoding = false;
    int64_t emitted = 0;   // ids delivered: planned ones and those the engine wrote on its own
    int64_t pos = 0;       // position in the planned reply
    int64_t rounds = 0;
    int64_t routed = 0;    // route records made (the model view): the k of the next one
    int32_t anchor = -1;   // the newest token not yet "run through the model": the prompt's last, then each round's last
    std::vector<int32_t> written;
    double t_submit = 0, t_prefill = 0, t_decode = 0, prompt_ms = -1, ttft_ms = -1;
    std::atomic<bool> cancel{false};
    double cancel_at = 0;

    // The id at reply position k, or -1 when the planned reply is over.
    int32_t at(int64_t k) const {
        const auto h = static_cast<int64_t>(head.size());
        if (k < h) return head[static_cast<size_t>(k)];
        k -= h;
        if (k < cycle_tokens && !cycle.empty()) return cycle[static_cast<size_t>(k % static_cast<int64_t>(cycle.size()))];
        if (k == cycle_tokens && end_after) return kEos;
        return -1;
    }
};

// Made-up routes for the model view that look like a model's: per layer 5 hot experts that drift slowly with the
// token count k (a step every 48 tokens, one rank at a time) and the others change with every token; kRouteTopK
// distinct ids < kRouteExperts.
void synthetic_route(SlotId request, int64_t k, uint16_t (&out)[kRouteLayers][kRouteTopK]) {
    for (int l = 0; l < kRouteLayers; ++l) {
        uint64_t used[kRouteExperts / 64] = {};
        for (int r = 0; r < kRouteTopK; ++r) {
            uint64_t h = (request * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(l) << 40) ^ (static_cast<uint64_t>(r) << 32);
            if (r >= 5) h ^= static_cast<uint64_t>(k) * 0xD6E8FEB86659FD93ull;
            else h ^= static_cast<uint64_t>((k + 9 * r) / 48) * 0xA0761D6478BD642Full;
            h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
            unsigned e = static_cast<unsigned>(h % kRouteExperts);
            while (used[e >> 6] >> (e & 63) & 1) e = (e + 1) % kRouteExperts;
            used[e >> 6] |= 1ull << (e & 63);
            out[l][r] = static_cast<uint16_t>(e);
        }
    }
}

// A made-up but deterministic distribution: the written token first.
TokenInfo made_up_info(int32_t id, int32_t n_top) {
    TokenInfo info;
    const uint32_t h = static_cast<uint32_t>(id) * 2654435761u;
    info.logprob = -static_cast<float>(h % 1000u) / 4000.0f;
    info.n_top = std::clamp(n_top, 0, kMaxTopLogprobs);
    for (int j = 0; j < info.n_top; ++j) {
        constexpr uint32_t kBase = text::tekken::kSpecialCount, kSpan = text::tekken::kVocab - kBase;   // ordinary tokens
        info.top_ids[static_cast<size_t>(j)] =
            j == 0 ? id : static_cast<int32_t>(kBase + (static_cast<uint32_t>(id) + 7919u * static_cast<uint32_t>(j)) % kSpan);
        info.top_logprobs[static_cast<size_t>(j)] = info.logprob - static_cast<float>(j);
    }
    return info;
}

int64_t directive(std::string_view text, std::string_view name, int64_t fallback) {
    const size_t at = text.rfind(name);
    if (at == std::string_view::npos) return fallback;
    int64_t v = 0;
    size_t i = at + name.size();
    bool any = false;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9' && v < 100'000'000) {
        v = v * 10 + (text[i++] - '0');
        any = true;
    }
    return any ? v : fallback;
}

}  // namespace

struct FakeEngine::Impl {
    const text::Tokenizer& tok;
    FakeOptions opt;
    std::atomic<double> decode_tok_s, prompt_tok_s;

    std::mutex mu;                                   // incoming, by_id, scripts, counters
    std::deque<std::unique_ptr<Job>> incoming;
    std::unordered_map<SlotId, Job*> by_id;
    struct Script {
        std::vector<int32_t> prompt, reply;
        std::vector<TokenInfo> info;
    };
    std::vector<Script> scripts;
    Counters counters;
    RouteLog routes;   // the model view: every round's records, watched or not (deterministic for the tests)
    SlotId next_id = 1;
    std::deque<FakeEngine::Seen> seen;   // the latest submits

    // Launch thread only.
    std::deque<std::unique_ptr<Job>> queue;
    std::vector<std::unique_ptr<Job>> rows;
    // prompt + reply of finished requests with their cache_salt and prompt length, newest first
    struct Conversation {
        std::string salt;
        std::vector<int32_t> tokens;
        int32_t prompt = 0;
    };
    std::deque<Conversation> conversations;
    CacheStatus cache_counts;   // the real engine's ConvCache counters, as far as this cache has them (launch thread)

    mutable std::shared_mutex snap_mu;
    StatusSnapshot snap;

#ifdef _WIN32
    HANDLE wake = nullptr;
    HANDLE timer = nullptr;
#else
    // The wake as an eventfd: a submit or a cancel adds to its counter, the launch thread waits on it with ppoll
    // (whose time limit has the kernel's timer resolution, as the Windows side's high-resolution timer has) and
    // reads the counter back to zero when it wakes, which is what an auto-reset event does.
    int wake = -1;
    void wake_up() const {
        const uint64_t one = 1;
        (void)!write(wake, &one, sizeof one);   // cannot block: the counter would have to reach 2^64 - 1
    }
    // Waits until a wake-up or until `ms` pass; a wake-up that came before the call ends it at once.
    void wait_wake(double ms) const {
        pollfd p{wake, POLLIN, 0};
        const auto ns = static_cast<int64_t>(ms * 1e6);
        const timespec limit{static_cast<time_t>(ns / 1'000'000'000), static_cast<long>(ns % 1'000'000'000)};
        if (ppoll(&p, 1, &limit, nullptr) > 0) {
            uint64_t n;
            (void)!read(wake, &n, sizeof n);
        }
    }
#endif
    std::atomic<bool> stop{false};
    std::thread thread;

    std::vector<int32_t> cycle_ids;   // the paragraph the default answer repeats

    Impl(const text::Tokenizer& t, const FakeOptions& o)
        : tok(t), opt(o), decode_tok_s(o.decode_tok_s), prompt_tok_s(o.prompt_tok_s) {
        opt.slots = std::clamp(opt.slots, 1, kMaxSlots);
        opt.tokens_per_round = std::max(1, opt.tokens_per_round);
        rows.resize(static_cast<size_t>(opt.slots));
        snap.n_ctx = opt.n_ctx;
        snap.total_slots = opt.slots;
        tok.encode("This is a deterministic reply from the fake engine. It repeats this paragraph until it has "
                   "written as many tokens as it was asked for.\n",
                   cycle_ids);
#ifdef _WIN32
        wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#else
        wake = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
#endif
        thread = std::thread([this] { run(); });
    }

    ~Impl() {
        stop.store(true);
#ifdef _WIN32
        SetEvent(wake);
        if (thread.joinable()) thread.join();
        if (wake) CloseHandle(wake);
        if (timer) CloseHandle(timer);
#else
        wake_up();
        if (thread.joinable()) thread.join();
        if (wake >= 0) close(wake);
#endif
    }

    // A call to the tool `want` of the prompt's [AVAILABLE_TOOLS] block (when empty: the tool at `index`, counted round
    // the list, so fake:calls=N names the tools in turn), with its first required (else first) parameter set to a value
    // of its type, as the model writes it: the name and the arguments JSON (json.dumps' spacing). False without such a
    // tool.
    static bool call_of(std::string_view text, std::string_view want, std::string& name, std::string& args,
                        int64_t index = 0) {
        const size_t at = text.rfind("[AVAILABLE_TOOLS]");
        if (at == std::string_view::npos) return false;
        const size_t b = at + 17, e = text.find("[/AVAILABLE_TOOLS]", b);
        if (e == std::string_view::npos) return false;
        json::Document doc;
        if (!doc.parse(text.substr(b, e - b))) return false;
        if (want.empty() && doc.root().size() > 0) index %= static_cast<int64_t>(doc.root().size());
        for (const json::Value& t : doc.root().items()) {
            const json::Value& fn = t["function"].is_object() ? t["function"] : t;
            const std::string_view n = fn["name"].as_string();
            if (n.empty() || (!want.empty() && want != n)) continue;
            if (want.empty() && index-- > 0) continue;
            const json::Value& params = fn["parameters"];
            std::string_view key;
            if (params["required"].size() > 0) key = params["required"][0].as_string();
            if (key.empty() && params["properties"].members().size() > 0) key = params["properties"].members()[0].key;
            name.assign(n);
            args = "{}";
            if (!key.empty()) {
                const std::string_view type = params["properties"][key]["type"].as_string();
                const char* value = type == "integer" ? "1"
                                    : type == "number"  ? "1.5"
                                    : type == "boolean" ? "true"
                                    : type == "array"   ? "[]"
                                    : type == "object"  ? "{}"
                                                        : "\"fake\"";
                std::string k;
                json::dump(json::Value::string(key), k);
                args = "{" + k + ": " + value + "}";
            }
            return true;
        }
        return false;
    }

    // The default reply (fake_engine.h): what the turn the prompt ends with asks for. The turn is what follows the
    // prompt's last [/INST] (a user turn) or [/TOOL_RESULTS] (results): nothing yet, a forced call's opening, or what a
    // pass before this one wrote (the server's next pass continues it).
    void plan(Job& j) {
        {
            std::lock_guard lock(mu);
            for (const Script& s : scripts) {
                if (s.prompt == j.prompt) {
                    j.head = s.reply;
                    j.head_info = s.info;
                    j.end_after = false;
                    return;
                }
            }
        }
        std::string text;
        tok.decode(j.prompt, text);
        const int64_t answer = directive(text, "fake:tokens=", opt.reply_tokens);
        const int64_t think = directive(text, "fake:think=", 0);
        j.fail_after = directive(text, "fake:fail=", -1);
        const bool nocall = text.find("fake:nocall") != std::string::npos;
        const int64_t calls = std::max<int64_t>(1, directive(text, "fake:calls=", 1));
        std::string call_to;   // fake:callto=NAME: the first call names NAME, which the request need not offer
        if (const size_t ct = text.rfind("fake:callto="); ct != std::string::npos)
            for (size_t i = ct + 12; i < text.size() && (std::isalnum(static_cast<unsigned char>(text[i])) || text[i] == '_' ||
                                                         text[i] == '-' || text[i] == '.'); ++i)
                call_to += text[i];
        // fake:args=scalar | broken | quotes: the first call's arguments are no complete JSON value (42, JSON with a
        // trailing comma, quotes without their backslashes): the parser ends such a call only at the next [TOOL_CALLS]
        // or at the reply's end.
        std::string first_args;
        if (text.find("fake:args=scalar") != std::string::npos) first_args = "42";
        else if (text.find("fake:args=broken") != std::string::npos) first_args = R"({"product": "fake",})";
        else if (text.find("fake:args=quotes") != std::string::npos) first_args = R"({"product": "a "fake" one"})";
        const bool stray = text.find("fake:strayargs") != std::string::npos;   // an [ARGS] in the text before the call
        const bool noargs = text.find("fake:noargs") != std::string::npos;     // the first call as name{...}, no [ARGS]
        std::string think_call;   // fake:thinkcall=NAME: a call to NAME written at the start of the thinking
        if (const size_t tc = text.rfind("fake:thinkcall="); tc != std::string::npos)
            for (size_t i = tc + 15; i < text.size() && (std::isalnum(static_cast<unsigned char>(text[i])) || text[i] == '_'); ++i)
                think_call += text[i];
        // The calls after the first: [TOOL_CALLS]name[ARGS]{...} to the next tools in turn.
        const auto more_calls = [&](int64_t from) {
            for (int64_t k = from; k < calls; ++k) {
                std::string name, args;
                if (!call_of(text, {}, name, args, k)) return;
                j.head.push_back(kToolCalls);
                tok.encode(name, j.head);
                j.head.push_back(kArgs);
                tok.encode(args, j.head);
            }
        };
        // The first call's name and arguments: to the first tool, or fake:callto's name with no arguments.
        const auto first_call = [&](std::string& name, std::string& args) {
            if (call_to.empty()) {
                if (!call_of(text, {}, name, args)) return false;
                if (!first_args.empty()) args = first_args;
                return true;
            }
            if (text.find("[AVAILABLE_TOOLS]") == std::string::npos) return false;
            name = call_to;
            args = "{}";
            return true;
        };

        size_t turn = j.prompt.size();
        while (turn > 0 && j.prompt[turn - 1] != kInstEnd && j.prompt[turn - 1] != kToolResultsEnd) --turn;
        const bool user = turn > 0 && j.prompt[turn - 1] == kInstEnd;
        const std::span<const int32_t> tail(j.prompt.data() + turn, j.prompt.size() - turn);
        // The turn's calls so far: the [TOOL_CALLS] after its last [/THINK] (one before it was thinking text,
        // RequestSpec::think_calls false; a call in the thinking ends it, and no [/THINK] follows).
        const auto calls_so_far = [&] {
            const auto from = std::find(tail.rbegin(), tail.rend(), kThinkEnd).base();
            return static_cast<int64_t>(std::count(from, tail.end(), kToolCalls));
        };
        // The model thinks at effort high and max (the settings the encoder wrote), not at low.
        const size_t settings = text.rfind("[MODEL_SETTINGS]");
        const bool effort_high = settings != std::string::npos &&
                                 (text.find("\"reasoning_effort\": \"high\"", settings) != std::string::npos ||
                                  text.find("\"reasoning_effort\": \"max\"", settings) != std::string::npos);

        // A call opened in the turn being written (a forced opening, or one a pass before wrote): the rest of it.
        if (!tail.empty() && tail.back() == kArgs) {
            size_t open = tail.size() - 1;
            while (open > 0 && tail[open - 1] != kToolCalls) --open;
            std::string want;
            if (open > 0) tok.decode(tail.subspan(open, tail.size() - 1 - open), want);
            const int64_t k = calls_so_far() - 1;   // its index
            std::string name, args;
            if (call_of(text, want, name, args)) {
                if (k <= 0 && !first_args.empty()) args = first_args;
                tok.encode(args, j.head);
                more_calls(std::max<int64_t>(1, k + 1));
            }
            return;
        }
        // "[TOOL_CALLS]" alone: the next call of the plan (a pass before may have written the first ones)
        if (!tail.empty() && tail.back() == kToolCalls) {
            const int64_t k = calls_so_far() - 1;
            std::string name, args;
            if (k == 0 ? first_call(name, args) : call_of(text, {}, name, args, k)) {
                tok.encode(name, j.head);
                j.head.push_back(kArgs);
                tok.encode(args, j.head);
                more_calls(k + 1);
            }
            return;
        }

        // Thinking in a fresh turn at effort high (a turn a pass before continued has thought already).
        if (tail.empty() && effort_high) {
            j.head.push_back(kThink);
            if (!think_call.empty()) {
                j.head.push_back(kToolCalls);
                tok.encode(think_call, j.head);
                j.head.push_back(kArgs);
                tok.encode("{}", j.head);
            }
            if (think > 0) {
                for (int64_t k = 0; k < think; ++k) j.head.push_back(cycle_ids[static_cast<size_t>(k) % cycle_ids.size()]);
            } else {
                tok.encode("The fake engine thinks about a prompt of " + std::to_string(j.prompt.size()) + " tokens.",
                           j.head);
            }
            if (text.find("fake:loop") != std::string::npos) {   // one token over and over, never closing
                j.cycle = {cycle_ids[1]};
                j.cycle_tokens = 1'000'000;
                return;
            }
            if (text.find("fake:thinkend") != std::string::npos) {   // the turn ends inside the thinking
                j.head.push_back(kEos);
                return;
            }
            j.head.push_back(kThinkEnd);
        }

        // A call to the first tool when the turn is the user's (not one continued after text of its own).
        const bool own_text = std::find_if(tail.begin(), tail.end(), [&](int32_t id) { return !tok.is_special(id); }) !=
                                  tail.end() &&
                              std::find(tail.begin(), tail.end(), kThinkEnd) == tail.end();
        if (user && !nocall && !own_text) {
            std::string name, args;
            if (first_call(name, args)) {
                if (stray) {
                    tok.encode("Plan:", j.head);
                    j.head.push_back(kArgs);
                }
                j.head.push_back(kToolCalls);
                tok.encode(name, j.head);
                if (!noargs) j.head.push_back(kArgs);
                tok.encode(args, j.head);
                more_calls(1);
                return;
            }
        }

        std::vector<int32_t> prefix;
        tok.encode("Fake reply to a prompt of " + std::to_string(j.prompt.size()) + " tokens. ", prefix);
        const int64_t n = std::max<int64_t>(0, answer);
        const auto np = std::min<int64_t>(n, static_cast<int64_t>(prefix.size()));
        j.head.insert(j.head.end(), prefix.begin(), prefix.begin() + np);
        j.cycle = cycle_ids;
        j.cycle_tokens = n - np;
    }

    // The longest common prefix with a cached conversation of the same salt; with `div`, the divergence from the one
    // with the longest (the newest of equals: the deque's first), as the real cache reports it (resume: the match)
    int32_t cached_prefix(const std::vector<int32_t>& prompt, const std::string& salt, CacheDivergence* div = nullptr) {
        size_t best = 0;
        const Conversation* parent = nullptr;
        for (size_t c = 0; c < conversations.size(); ++c) {
            if (conversations[c].salt != salt) continue;   // different salts never share cells
            const auto& conv = conversations[c].tokens;
            const size_t n = std::min(conv.size(), prompt.size());
            size_t i = 0;
            while (i < n && conv[i] == prompt[i]) ++i;
            if (i > best) best = i, parent = &conversations[c];
        }
        if (!prompt.empty() && best >= prompt.size()) best = prompt.size() - 1;   // at least one token is read
        if (div && parent) {
            size_t lcp = 0;
            while (lcp < parent->tokens.size() && lcp < prompt.size() && parent->tokens[lcp] == prompt[lcp]) ++lcp;
            CacheDivergence d = cache_divergence(parent->tokens, parent->prompt, prompt, static_cast<int32_t>(lcp));
            if (d.ideal >= 0) {
                d.resume = static_cast<int32_t>(best);
                d.lost = std::max(0, d.end - d.resume);
                ++cache_counts.divergences, cache_counts.divergence_tokens_lost += d.lost;
                cache_counts.divergence_last_at = d.at, cache_counts.divergence_last_ideal = d.ideal;
                *div = d;
            }
        }
        return static_cast<int32_t>(best);
    }

    void finish(std::unique_ptr<Job>& slot_job, FinishReason why, const char* error = nullptr) {
        Job& j = *slot_job;
        const double now = mono_ms();
        Finish f;
        f.reason = why;
        f.slot = j.slot;
        f.prompt_tokens = static_cast<int32_t>(j.prompt.size());
        f.cached_tokens = j.cached;
        f.divergence = j.divergence;
        f.predicted_n = static_cast<int32_t>(j.emitted);
        f.decoded_n = static_cast<int32_t>(j.emitted);
        f.prompt_ms = j.prompt_ms >= 0 ? j.prompt_ms : (j.t_prefill > 0 ? now - j.t_prefill : 0.0);
        f.predicted_ms = j.decoding ? now - j.t_decode : 0.0;
        f.draft_n = static_cast<int32_t>(j.rounds * 7);
        f.draft_accepted = static_cast<int32_t>(std::max<int64_t>(0, j.emitted - j.rounds));
        {
            size_t m = 0;
            while (m < j.prediction.size() && m < j.written.size() && j.prediction[m] == j.written[m]) ++m;
            f.prediction_accepted = static_cast<int32_t>(m);
        }
        f.error = error;
        // the conversation stays cached, as the real engine keeps it (not with cache_prompt false)
        if (j.decoding && why != FinishReason::error && j.cache) {
            std::vector<int32_t> conv = j.prompt;
            for (int32_t id : j.written)
                if (id != kEos) conv.push_back(id);
            if (j.stopped_at_call) conv.pop_back();   // the [TOOL_CALLS] that ended it: the real engine never feeds it
            conversations.push_front(Conversation{j.salt, std::move(conv), static_cast<int32_t>(j.prompt.size())});
            while (conversations.size() > static_cast<size_t>(std::max(1, opt.cache_conversations))) {
                conversations.pop_back();
                ++cache_counts.evictions;
            }
        }
        {
            std::lock_guard lock(mu);
            by_id.erase(j.id);
            ++counters.finished;
            for (FakeEngine::Seen& v : seen)
                if (v.request == j.id) v.written = j.emitted, v.stopped_at_call = j.stopped_at_call;
            if (why == FinishReason::cancelled) {
                ++counters.cancelled;
                if (j.cancel_at > 0) counters.last_cancel_ms = now - j.cancel_at;
            }
        }
        Sink* sink = j.sink;
        slot_job.reset();
        sink->done(f);
    }

    // After the engine ended the thinking itself: the plan goes on behind its own [/THINK], or, without one, with a
    // short answer. `from` is the first planned position still to come; pos is left one before the next id.
    void skip_thinking(Job& j, int64_t from) {
        for (int64_t k = from; k < static_cast<int64_t>(j.head.size()); ++k) {
            if (j.head[static_cast<size_t>(k)] == kThinkEnd) {
                j.pos = k;   // one before k + 1
                return;
            }
        }
        j.head.clear();
        j.head_info.clear();
        tok.encode("The engine closed the thinking; this is the answer.", j.head);
        j.head.push_back(kEos);
        j.cycle.clear();
        j.cycle_tokens = 0;
        j.end_after = false;
        j.pos = -1;
    }

    // ThinkControl for a planned id (engine_api.h): inside the thinking from the model's [THINK] to its [/THINK] or a
    // [TOOL_CALLS] that may start a call there (RequestSpec::think_calls), and back in it after such a call that went
    // out as text (RequestSpec::text_call, lever 70). True: the id is not written (an end token).
    bool think_step(Job& j, int32_t id) {
        auto put = [&](const std::vector<int32_t>& a) {
            j.inject.insert(j.inject.end(), a.begin(), a.end());
            j.think = CallTrack{};   // the engine's own ids end the thinking
        };
        if (j.think.at != CallPlace::thinking) {
            call_step(j.think, id, j.think_calls, j.text_call);
            if (id == kThink && j.think.at == CallPlace::thinking && j.spent) {   // opened again after the wrap-up:
                put(j.close);                                                      // closed at once, behind the [THINK]
                skip_thinking(j, j.pos + 1);
                j.inject.push_front(kThink);
                ++j.pos;
                return true;
            }
            return false;
        }
        if (id == kEos) {
            put(j.close);
            skip_thinking(j, j.pos + 1);
            ++j.pos;
            return true;
        }
        call_step(j.think, id, j.think_calls, j.text_call);
        if (j.think.at != CallPlace::thinking) return false;   // its [/THINK], or a [TOOL_CALLS] that opens a call
        ++j.thought;
        j.run_n = id == j.run_id ? j.run_n + 1 : 1;
        j.run_id = id;
        if (j.budget > 0 && j.thought >= j.budget) {
            j.spent = true;
            put(j.wrap);
            skip_thinking(j, j.pos + 1);
        } else if (j.loop_tokens > 0 && j.run_n >= j.loop_tokens) {
            put(j.close);
            skip_thinking(j, j.pos + 1);
        }
        return false;
    }

    // RequestSpec::one_call after id was written: true when it starts a second call (the request ends with it)
    static bool ends_call(Job& j, int32_t id) {
        if (j.one_call && second_call(j.place.at, id)) {
            j.stopped_at_call = true;
            return true;
        }
        call_step(j.place, id, j.think_calls, j.text_call);
        return false;
    }

    void step_decode(std::unique_ptr<Job>& slot_job) {
        Job& j = *slot_job;
        int32_t ids[64];
        TokenInfo infos[64];
        int n = 0;
        FinishReason end = FinishReason::stop;
        bool over = false;
        const int per_round = std::min(opt.tokens_per_round, 64);
        while (n < per_round) {
            if (j.fail_after >= 0 && j.emitted >= j.fail_after) break;
            if (j.emitted >= j.max_tokens) {
                over = true;
                end = FinishReason::length;
                break;
            }
            if (!j.inject.empty()) {   // written by the engine itself (ThinkControl): no logprobs of their own
                ids[n] = j.inject.front();
                j.inject.pop_front();
                if (j.top_logprobs >= 0) infos[n] = TokenInfo{};
                j.written.push_back(ids[n]);
                ++n;
                ++j.emitted;
                if (ends_call(j, ids[n - 1])) {
                    over = true;
                    end = FinishReason::stop;
                    break;
                }
                continue;
            }
            const int32_t id = j.at(j.pos);
            if (id < 0) {   // a scripted reply without an end token: it was cut by the cap when it was captured
                over = true;
                end = FinishReason::length;
                break;
            }
            const auto k = static_cast<size_t>(j.pos);
            if (j.watch && think_step(j, id)) continue;   // the engine took over: the planned id is not written
            ids[n] = id;
            if (j.top_logprobs >= 0) {
                if (k < j.head_info.size()) {
                    infos[n] = j.head_info[k];
                    infos[n].n_top = std::min(infos[n].n_top, j.top_logprobs);
                } else {
                    infos[n] = made_up_info(id, j.top_logprobs);
                }
            }
            ++n;
            ++j.emitted;
            ++j.pos;
            j.written.push_back(id);
            if (id == kEos || std::find(j.stop_ids.begin(), j.stop_ids.end(), id) != j.stop_ids.end() || ends_call(j, id)) {
                over = true;
                end = FinishReason::stop;
                break;
            }
        }
        ++j.rounds;
        if (n > 0) {   // the model view, as the engine shows it: the anchor and every id of the round but the last
            uint16_t ex[kRouteLayers][kRouteTopK];
            for (int i = 0; i < n; ++i) {
                const int32_t t = i == 0 ? j.anchor : ids[i - 1];
                synthetic_route(j.id, j.routed++, ex);
                routes.push(j.id, j.slot, t, &ex[0][0]);
            }
            j.anchor = ids[n - 1];
        }
        if (n > 0) {
            if (j.ttft_ms < 0) j.ttft_ms = mono_ms() - j.t_submit;
            j.sink->tokens({ids, static_cast<size_t>(n)},
                           j.top_logprobs >= 0 ? std::span<const TokenInfo>(infos, static_cast<size_t>(n))
                                               : std::span<const TokenInfo>());
        }
        if (j.fail_after >= 0 && j.emitted >= j.fail_after && !over) {
            finish(slot_job, FinishReason::error, "the fake engine failed on purpose (fake:fail)");
            return;
        }
        if (over) finish(slot_job, end);
    }

    void publish() {
        StatusSnapshot s;
        s.round = counters_rounds;
        s.n_ctx = opt.n_ctx;
        s.total_slots = opt.slots;
        s.queued = static_cast<int32_t>(queue.size());
        s.cache = cache_counts;
        s.cache.conversations = s.cache.idle = static_cast<int32_t>(conversations.size());
        const double now = mono_ms();
        for (size_t r = 0; r < rows.size(); ++r) {
            SlotStatus& st = s.slots[r];
            const Job* j = rows[r].get();
            if (!j) continue;
            st.request = j->id;
            st.state = j->decoding ? SlotState::decoding : SlotState::prefill;
            st.prompt_tokens = static_cast<int32_t>(j->prompt.size());
            st.prefill_done = j->decoding ? st.prompt_tokens : static_cast<int32_t>(j->processed);
            st.reused = j->cached;
            st.generated = static_cast<int32_t>(j->emitted);
            st.max_tokens = j->max_tokens;
            st.ctx_used = st.prefill_done + st.generated;
            const double dt = j->decoding ? now - j->t_decode : 0.0;
            st.tok_s = dt > 0 ? static_cast<float>(static_cast<double>(j->emitted) * 1000.0 / dt) : 0.0f;
            st.draft_len = j->rounds > 0 ? static_cast<float>(static_cast<double>(j->emitted) / static_cast<double>(j->rounds)) : 0.0f;
            st.drafts_offered = j->rounds * 7;
            st.drafts_accepted = std::max<int64_t>(0, j->emitted - j->rounds);
            st.ttft_s = j->ttft_ms >= 0 ? j->ttft_ms / 1000.0 : -1.0;
            st.prompt_ms = j->prompt_ms;
            st.read_ms = j->prompt_ms >= 0 ? j->prompt_ms : j->t_prefill > 0 ? now - j->t_prefill : 0.0;
        }
        std::unique_lock lock(snap_mu);
        snap = s;
    }
    uint64_t counters_rounds = 0;

    void sleep_ms(double ms) {
        if (ms <= 0.05) return;
#ifdef _WIN32
        if (ms < 0.3) {
            SwitchToThread();
            return;
        }
        LARGE_INTEGER due;
        due.QuadPart = -static_cast<LONGLONG>(ms * 10000.0);   // 100 ns units, relative
        if (timer && SetWaitableTimerEx(timer, &due, 0, nullptr, nullptr, nullptr, 0)) {
            HANDLE hs[2] = {timer, wake};
            WaitForMultipleObjects(2, hs, FALSE, INFINITE);   // a submit wakes the loop early: fine for a fake
        } else {
            Sleep(static_cast<DWORD>(ms));
        }
#else
        if (ms < 0.3) {
            sys::yield_thread();
            return;
        }
        wait_wake(ms);   // a submit wakes the loop early here too
#endif
    }

    void run() {
        double prev = mono_ms();
        while (!stop.load()) {
            {
                std::lock_guard lock(mu);
                while (!incoming.empty()) {
                    queue.push_back(std::move(incoming.front()));
                    incoming.pop_front();
                }
            }
            // Cancelled while queued: no slot, nothing written.
            for (auto it = queue.begin(); it != queue.end();) {
                if ((*it)->cancel.load()) {
                    std::unique_ptr<Job> j = std::move(*it);
                    it = queue.erase(it);
                    finish(j, FinishReason::cancelled);
                } else {
                    ++it;
                }
            }
            for (size_t r = 0; r < rows.size() && !queue.empty(); ++r) {
                if (rows[r]) continue;
                rows[r] = std::move(queue.front());
                queue.pop_front();
                Job& j = *rows[r];
                j.slot = static_cast<int32_t>(r);
                j.cached = j.cache ? cached_prefix(j.prompt, j.salt, &j.divergence) : 0;
                j.processed = j.cached;
                ++cache_counts.lookups;
                if (j.cached > 0) ++cache_counts.hits, cache_counts.tokens_reused += j.cached;
                j.t_prefill = mono_ms();
            }

            const double now = mono_ms();
            const double dt = std::min(now - prev, 1000.0);
            prev = now;
            bool any = false;
            for (auto& slot_job : rows) {
                if (!slot_job) continue;
                any = true;
                Job& j = *slot_job;
                if (j.cancel.load()) {   // latched at the start of the round (A12)
                    finish(slot_job, FinishReason::cancelled);
                    continue;
                }
                if (!j.decoding) {
                    const double total = static_cast<double>(j.prompt.size());
                    // No minimum per round: rounds can be far shorter than one prompt token's time.
                    const double before = j.processed;
                    j.processed = std::min(total, j.processed + prompt_tok_s.load() * dt / 1000.0);
                    // Progress per 256-token chunk, as an engine reports per prefill chunk, and at the end.
                    if (static_cast<int64_t>(before) / 256 == static_cast<int64_t>(j.processed) / 256 && j.processed < total)
                        continue;
                    Progress p;
                    p.total = static_cast<int32_t>(j.prompt.size());
                    p.cached = j.cached;
                    p.processed = static_cast<int32_t>(j.processed);
                    p.ms = mono_ms() - j.t_prefill;
                    j.sink->progress(p);
                    if (j.processed >= total) {
                        j.decoding = true;
                        j.anchor = j.prompt.back();
                        j.t_decode = mono_ms();
                        j.prompt_ms = j.t_decode - j.t_prefill;
                    }
                    continue;
                }
                step_decode(slot_job);
            }
            ++counters_rounds;
            {
                std::lock_guard lock(mu);
                counters.rounds = counters_rounds;
            }
            publish();

            bool waiting;
            {
                std::lock_guard lock(mu);
                waiting = !incoming.empty();
            }
            bool active = !queue.empty() || waiting;
            for (auto& r : rows) active = active || r != nullptr;
            if (!any && !active) {
#ifdef _WIN32
                WaitForSingleObject(wake, 100);
#else
                wait_wake(100);
#endif
                prev = mono_ms();
                continue;
            }
            const double period = opt.tokens_per_round * 1000.0 / std::max(1.0, decode_tok_s.load());
            sleep_ms(period - (mono_ms() - now));
        }
        // Shutting down: every request still known ends as cancelled.
        for (auto& r : rows)
            if (r) finish(r, FinishReason::cancelled);
        {
            std::lock_guard lock(mu);
            while (!incoming.empty()) {
                queue.push_back(std::move(incoming.front()));
                incoming.pop_front();
            }
        }
        while (!queue.empty()) {
            std::unique_ptr<Job> j = std::move(queue.front());
            queue.pop_front();
            finish(j, FinishReason::cancelled);
        }
    }
};

FakeEngine::FakeEngine(const text::Tokenizer& tok, const FakeOptions& options)
    : impl_(std::make_unique<Impl>(tok, options)) {}

FakeEngine::~FakeEngine() = default;

void FakeEngine::script(std::vector<int32_t> prompt, std::vector<int32_t> reply, std::vector<TokenInfo> info) {
    std::lock_guard lock(impl_->mu);
    impl_->scripts.push_back({std::move(prompt), std::move(reply), std::move(info)});
}

void FakeEngine::set_speed(double decode_tok_s, double prompt_tok_s) {
    impl_->decode_tok_s.store(std::max(1.0, decode_tok_s));
    impl_->prompt_tok_s.store(std::max(1.0, prompt_tok_s));
}

Result<SlotId> FakeEngine::submit(const RequestSpec& spec, Sink* sink) {
    if (!sink) return std::unexpected(Error{"no sink"});
    if (spec.ids.empty()) return std::unexpected(Error{"empty prompt"});
    if (spec.max_tokens <= 0) return std::unexpected(Error{"max_tokens must be positive"});
    if (static_cast<int64_t>(spec.ids.size()) + spec.max_tokens > impl_->opt.n_ctx)
        return std::unexpected(Error{"the request does not fit into the context"});
    // Pictures: each span's rows must lie on [IMG] tokens in Mistral's layout (row r ends with a break or the end).
    Seen seen;
    for (const MediaRows& m : spec.media) {
        if (!m.rows || m.gh < 1 || m.gw < 1 || m.cell < 0 ||
            static_cast<int64_t>(m.cell) + int64_t{m.gh} * (m.gw + 1) > static_cast<int64_t>(spec.ids.size()))
            return std::unexpected(Error{"media: a span outside the prompt"});
        for (int32_t r = 0; r < m.gh; ++r) {
            const size_t row = static_cast<size_t>(m.cell) + static_cast<size_t>(r) * (m.gw + 1);
            for (int32_t c = 0; c < m.gw; ++c)
                if (spec.ids[row + c] != text::tekken::kImg) return std::unexpected(Error{"media: a row not on [IMG]"});
            if (spec.ids[row + m.gw] != (r + 1 < m.gh ? text::tekken::kImgBreak : text::tekken::kImgEnd))
                return std::unexpected(Error{"media: a row without its break"});
        }
        seen.media.push_back({m.cell, m.gh, m.gw, m.key});
    }
    seen.prompt_tokens = spec.ids.size();
    seen.ids.assign(spec.ids.begin(), spec.ids.end());
    seen.think = spec.think.thinking;
    seen.sampling = spec.sampling;
    auto j = std::make_unique<Job>();
    j->sink = sink;
    j->prompt.assign(spec.ids.begin(), spec.ids.end());
    j->max_tokens = spec.max_tokens;
    j->stop_ids.assign(spec.stop_ids.begin(), spec.stop_ids.end());
    j->top_logprobs = std::min(spec.top_logprobs, kMaxTopLogprobs);
    j->salt.assign(spec.cache_salt);
    seen.cache_salt.assign(spec.cache_salt);
    j->cache = spec.cache_prompt;
    seen.cache_prompt = spec.cache_prompt;
    j->prediction.assign(spec.prediction.begin(), spec.prediction.end());
    seen.prediction = j->prediction;
    seen.one_call = spec.one_call;
    seen.think_calls = spec.think_calls;
    j->one_call = spec.one_call && !impl_->opt.ignore_one_call;
    j->think_calls = spec.think_calls;
    j->place = call_track_start(spec.ids);
    j->text_call = spec.text_call;
    if (impl_->opt.think_control) {   // ThinkControl::after is left out: a planned call follows its [/THINK] anyway
        const ThinkControl& t = spec.think;
        j->watch = t.thinking;
        j->budget = t.budget;
        j->loop_tokens = t.loop_tokens;
        j->wrap.assign(t.wrap.begin(), t.wrap.end());
        j->close.assign(t.close.begin(), t.close.end());
    }
    j->t_submit = mono_ms();
    impl_->plan(*j);
    SlotId id;
    {
        std::lock_guard lock(impl_->mu);
        id = impl_->next_id++;
        j->id = id;
        impl_->by_id[id] = j.get();
        ++impl_->counters.submitted;
        impl_->incoming.push_back(std::move(j));
        seen.request = id;
        impl_->seen.push_back(std::move(seen));
        if (impl_->seen.size() > 64) impl_->seen.pop_front();
    }
#ifdef _WIN32
    SetEvent(impl_->wake);
#else
    impl_->wake_up();
#endif
    return id;
}

void FakeEngine::cancel(SlotId id) {
    std::lock_guard lock(impl_->mu);
    const auto it = impl_->by_id.find(id);
    if (it == impl_->by_id.end()) return;
    if (!it->second->cancel.exchange(true)) it->second->cancel_at = mono_ms();
#ifdef _WIN32
    SetEvent(impl_->wake);
#else
    impl_->wake_up();
#endif
}

bool FakeEngine::think_control() const { return impl_->opt.think_control; }

size_t FakeEngine::routes(uint64_t since, std::span<RouteRecord> out, RouteRead* read) const {
    return impl_->routes.read(since, out, read);
}

StatusSnapshot FakeEngine::status() const {
    std::shared_lock lock(impl_->snap_mu);
    return impl_->snap;
}

FakeEngine::Counters FakeEngine::counters() const {
    std::lock_guard lock(impl_->mu);
    return impl_->counters;
}

std::vector<FakeEngine::Seen> FakeEngine::seen() const {
    std::lock_guard lock(impl_->mu);
    return {impl_->seen.begin(), impl_->seen.end()};
}

}  // namespace fp4::server
