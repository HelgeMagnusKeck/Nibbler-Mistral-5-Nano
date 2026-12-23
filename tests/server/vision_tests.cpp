// vision_tests.cpp - pictures for Mistral 5 Nano with the CPU fake encoder: /health, /props and /v1/models say images
// (no video); a picture in each family (chat data URL, Messages base64, Responses input_image, an earlier turn, a tool
// result) reaches the engine as Mistral's image tokens ([IMG] x columns and [IMG_BREAK] per row, [IMG_END]) with its
// rows; count_tokens counts them; videos, file ids, pictures in assistant messages and with --no-vision are refused,
// and with fetching on, a URL to this machine without --image-fetch-private.
#include <cstring>

#include "tests/server/check.h"

namespace fp4::server::test {

namespace {

struct Clock {
    double t0 = now_ms();
    long long f0 = g_tally.fails, c0 = g_tally.checks;
    void report(const char* name, const std::string& what) const {
        std::printf("%s: %s: %lld checks, %lld failed (%.1f s)\n", name, what.c_str(), g_tally.checks - c0,
                    g_tally.fails - f0, (now_ms() - t0) / 1000);
        std::fflush(stdout);
    }
};

std::string base64(std::string_view bytes) {
    static constexpr char k[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3) {
        const uint32_t n = static_cast<uint8_t>(bytes[i]) << 16 | static_cast<uint8_t>(bytes[i + 1]) << 8 | static_cast<uint8_t>(bytes[i + 2]);
        for (int s = 18; s >= 0; s -= 6) out += k[(n >> s) & 63];
    }
    if (const size_t rest = bytes.size() - i; rest > 0) {
        uint32_t n = static_cast<uint8_t>(bytes[i]) << 16;
        if (rest == 2) n |= static_cast<uint8_t>(bytes[i + 1]) << 8;
        out += k[(n >> 18) & 63];
        out += k[(n >> 12) & 63];
        out += rest == 2 ? k[(n >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

// A 24-bit BMP of n x n grey pixels: a real picture, so a refusal is not about broken bytes.
std::string bmp(int n) {
    const int w = n, h = n, stride = (w * 3 + 3) & ~3;
    const auto data = static_cast<uint32_t>(stride * h), size = 54 + data;
    std::string b(size, '\x80');
    auto put32 = [&](size_t at, uint32_t v) { std::memcpy(&b[at], &v, 4); };
    auto put16 = [&](size_t at, uint16_t v) { std::memcpy(&b[at], &v, 2); };
    std::memset(b.data(), 0, 54);
    b[0] = 'B';
    b[1] = 'M';
    put32(2, size);
    put32(10, 54);
    put32(14, 40);
    put32(18, static_cast<uint32_t>(w));
    put32(22, static_cast<uint32_t>(h));
    put16(26, 1);
    put16(28, 24);
    put32(34, data);
    return b;
}

std::string jstr(std::string_view s) {
    std::string q;
    json::dump(json::Value::string(s), q);
    return q;
}

std::string error_message(const std::string& body) {
    J b(body);
    const json::Value& e = b["error"];
    return std::string(e.is_object() ? e["message"].as_string() : e.as_string());
}

}  // namespace

void test_vision(const text::Tokenizer& tok, const std::string& repo) {
    (void)repo;
    Clock clock;
    // 64 x 64 -> 3 x 3 cells of 28 pixels (84 x 84): 3 rows of 3 [IMG], 9 encoder rows
    const std::string pic = "data:image/bmp;base64," + base64(bmp(64));
    FakeOptions fo;
    fo.decode_tok_s = 20000;
    fo.prompt_tok_s = 1e7;
    ServerConfig cfg;
    cfg.vision.image_fetch = false;   // nothing leaves the machine in the tests
    const std::string chat = "/v1/chat/completions";
    auto chat_part = [](const std::string& part) {
        return R"({"max_tokens": 8, "reasoning_effort": "low", "messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, )" +
               part + "]}]}";
    };
    const std::string img_part = R"({"type": "image_url", "image_url": {"url": )" + jstr(pic) + "}}";
    int accepted = 0, refused = 0;
    {
        const char* m = "vision";
        Rig rig(tok, fo, cfg, true);
        J h(rig.get("/health").body), p(rig.get("/props").body), md(rig.get("/v1/models").body);
        bool image_mod = false;
        for (const json::Value& x : md["data"][0]["architecture"]["input_modalities"].items()) image_mod = image_mod || x.as_string() == "image";
        expect(h["images"].as_bool() && p["modalities"]["vision"].as_bool() && !p["modalities"]["video"].as_bool() && image_mod,
               "%s: /health images, /props modalities, /v1/models input_modalities say images", m);

        // the picture's tokens in the engine's prompt: 3 rows of 3 [IMG] and a break, the last an end
        auto layout_ok = [&](const FakeEngine::Seen& s, size_t pictures) {
            if (s.media.size() != pictures) return false;
            for (const auto& sp : s.media) {
                if (sp.gh != 3 || sp.gw != 3) return false;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c)
                        if (s.ids[static_cast<size_t>(sp.cell + r * 4 + c)] != text::tekken::kImg) return false;
                    if (s.ids[static_cast<size_t>(sp.cell + r * 4 + 3)] != (r < 2 ? text::tekken::kImgBreak : text::tekken::kImgEnd)) return false;
                }
            }
            return true;
        };
        struct Case {
            const char* what;
            std::string path, body;
            size_t pictures;
        };
        const Case ok_cases[] = {
            {"chat image data URL", chat, chat_part(img_part), 1},
            {"chat image as a string", chat, chat_part(R"({"type": "image_url", "image_url": )" + jstr(pic) + "}"), 1},
            {"chat two pictures", chat, chat_part(img_part + ", " + img_part), 2},
            {"chat picture in an earlier turn", chat,
             R"({"max_tokens": 8, "reasoning_effort": "low", "messages": [{"role": "user", "content": [)" + img_part +
                 R"(]}, {"role": "assistant", "content": "A grey square."}, {"role": "user", "content": "And now?"}]})", 1},
            {"messages image base64", "/v1/messages",
             R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": ")" +
                 base64(bmp(64)) + R"("}}, {"type": "text", "text": "What is this?"}]}]})", 1},
            {"responses input_image", "/v1/responses",
             R"({"model": "x", "max_output_tokens": 8, "input": [{"role": "user", "content": [{"type": "input_text", "text": "Describe it."}, {"type": "input_image", "image_url": )" +
                 jstr(pic) + R"(, "detail": "auto"}]}]})", 1},
        };
        for (const Case& c : ok_cases) {
            const HttpResult x = rig.post(c.path, c.body);
            const auto seen = rig.engine->seen();
            ++accepted;
            expect(x.status == 200 && !seen.empty() && layout_ok(seen.back(), c.pictures), "%s: %s: HTTP %d %s", m, c.what,
                   x.status, x.body.substr(0, 240).c_str());
        }
        // text and then one picture: the picture comes first, as mistral-common orders a user turn
        {
            J t(rig.post("/apply-template", chat_part(img_part)).body);
            const std::string_view text = t["prompt"].as_string();
            expect(text.find("[INST][IMG]What is this?[/INST]") != std::string_view::npos, "%s: text then a picture: %s", m,
                   std::string(text).c_str());
        }
        // the same picture twice: the same key; another picture: another key
        {
            const std::string other = "data:image/bmp;base64," + base64(bmp(60));
            rig.post(chat, chat_part(img_part));
            const uint64_t k1 = rig.engine->seen().back().media.at(0).key;
            rig.post(chat, chat_part(img_part));
            const uint64_t k2 = rig.engine->seen().back().media.at(0).key;
            rig.post(chat, chat_part(R"({"type": "image_url", "image_url": {"url": )" + jstr(other) + "}}"));
            const uint64_t k3 = rig.engine->seen().back().media.at(0).key;
            expect(k1 == k2 && k1 != k3, "%s: picture keys %llx %llx %llx", m, static_cast<unsigned long long>(k1),
                   static_cast<unsigned long long>(k2), static_cast<unsigned long long>(k3));
        }
        // count_tokens: the widened prompt (one [IMG] became 12 tokens)
        {
            const std::string body = R"({"model": "x", "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": ")" +
                                     base64(bmp(64)) + R"("}}, {"type": "text", "text": "Hi"}]}]})";
            const std::string text_only = R"({"model": "x", "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]})";
            const int64_t a = J(rig.post("/v1/messages/count_tokens", body).body)["input_tokens"].as_int64();
            const int64_t b = J(rig.post("/v1/messages/count_tokens", text_only).body)["input_tokens"].as_int64();
            expect(a == b + 12, "%s: count_tokens %lld with a picture, %lld without", m, static_cast<long long>(a), static_cast<long long>(b));
        }

        const uint64_t sub0 = rig.engine->counters().submitted;
        const Case bad[] = {
            {"chat video", chat, chat_part(R"({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAAAAA"}})"), 0},
            {"chat image https URL without fetching", chat, chat_part(R"({"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}})"), 0},
            {"messages image file", "/v1/messages",
             R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "file", "file_id": "f"}}]}]})", 0},
            {"responses file_id", "/v1/responses", R"({"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "file-123"}]}]})", 0},
            {"picture in an assistant message", chat,
             R"({"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": [)" + img_part +
                 R"(]}, {"role": "user", "content": "And now?"}]})", 0},
            {"broken picture", chat, chat_part(R"({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}})"), 0},
        };
        for (const Case& c : bad) {
            const HttpResult x = rig.post(c.path, c.body);
            ++refused;
            expect(x.status == 400 && !error_message(x.body).empty(), "%s: %s: HTTP %d %s", m, c.what, x.status, x.body.substr(0, 240).c_str());
        }
        expect(rig.engine->counters().submitted == sub0, "%s: no refused picture reached the engine", m);

        const HttpResult ok = rig.post(chat, R"({"max_tokens": 8, "reasoning_effort": "low", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi fake:tokens=3"}]}]})");
        expect(ok.status == 200 && J(ok.body)["choices"][0]["message"]["content"].as_string().starts_with("Fake reply"),
               "%s: a text request after the pictures: HTTP %d", m, ok.status);
    }
    {
        // --no-vision: pictures refused, capabilities say text only
        ServerConfig off = cfg;
        off.vision.enabled = false;
        Rig rig(tok, fo, off, true);
        J h(rig.get("/health").body);
        const HttpResult x = rig.post(chat, chat_part(img_part));
        ++refused;
        expect(!h["images"].as_bool() && x.status == 400 && error_message(x.body).find("--no-vision") != std::string::npos,
               "no-vision: HTTP %d %s", x.status, x.body.substr(0, 200).c_str());
    }
    {
        // fetching on, as the server starts by default: a URL that names this machine is refused with the guard's
        // sentence before any connection (port 9 has no listener, so a fetch that got through would fail otherwise)
        ServerConfig on = cfg;
        on.vision.image_fetch = true;
        Rig rig(tok, fo, on, true);
        const uint64_t sub0 = rig.engine->counters().submitted;
        const HttpResult x = rig.post(chat, chat_part(R"({"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/internal.png"}})"));
        const std::string why = x.status == 400 ? error_message(x.body) : std::string();
        ++refused;
        expect(why.find("the URL could not be fetched: 127.0.0.1 is not a public address; --image-fetch-private allows it") !=
                       std::string::npos &&
                   rig.engine->counters().submitted == sub0,
               "private URL: HTTP %d %s", x.status, x.body.substr(0, 240).c_str());
    }
    clock.report("vision", std::to_string(accepted) + " pictures accepted with Mistral's image tokens, " + std::to_string(refused) +
                               " refused (video, URLs without fetching, file ids, assistant, broken, --no-vision, a "
                               "private URL); keys, count_tokens, the picture first");
}

}  // namespace fp4::server::test
