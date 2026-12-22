// vision_tests.cpp - text-only refusal behavior and the successful Mistral image path through the fake tower.
#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>

#include "src/net/http.h"
#include "src/server/vision.h"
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

struct PictureServer {
    std::unique_ptr<net::Server> http;
    std::string bytes;
    uint16_t port = 0;
    std::atomic<int> requests{0};

    explicit PictureServer(std::string image) : bytes(std::move(image)) {
        net::Config cfg;
        cfg.address = "127.0.0.1";
        cfg.port = 0;
        http = std::make_unique<net::Server>(cfg);
        http->route(net::Method::kGet, "/*", [this](net::Request&, net::Response& res) {
            ++requests;
            res.send(200, "image/bmp", bytes);
        });
    }
    bool start() {
        if (!http->start()) return false;
        port = http->port();
        return true;
    }
    ~PictureServer() { http->stop(1000); }
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port) + "/picture.bmp"; }
};

}  // namespace

void test_vision(const text::Tokenizer& tok, const std::string& repo) {
    Clock clock;
    const std::string pic = "data:image/bmp;base64," + base64(bmp(64));   // 16K characters: the monitor elides it
    FakeOptions fo;
    fo.decode_tok_s = 20000;
    fo.prompt_tok_s = 1e7;
    int refusals = 0;
    {
        const char* m = "text only";
        Rig rig(tok, fo);

        // ---- capabilities: text only
        J h(rig.get("/health").body), p(rig.get("/props").body), md(rig.get("/v1/models").body);
        bool image_mod = false;
        for (const json::Value& x : md["data"][0]["architecture"]["input_modalities"].items())
            image_mod = image_mod || x.as_string() != "text";
        expect(h["images"].is_bool() && !h["images"].as_bool() && p["modalities"]["vision"].is_bool() &&
                   !p["modalities"]["vision"].as_bool() && !p["modalities"]["video"].as_bool() && !image_mod,
               "%s: /health images, /props modalities, /v1/models input_modalities say text only", m);

        // ---- pictures and video in every family: 400, nothing reaches the engine
        const uint64_t sub0 = rig.engine->counters().submitted;
        struct Case {
            const char* what;
            std::string path, body;
        };
        const std::string chat = "/v1/chat/completions";
        auto chat_part = [](const std::string& part) {
            return R"({"max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, )" + part +
                   "]}]}";
        };
        const Case cases[] = {
            {"chat image data URL", chat, chat_part(R"({"type": "image_url", "image_url": {"url": )" + jstr(pic) + "}}")},
            {"chat image https URL", chat, chat_part(R"({"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}})")},
            {"chat image as a string", chat, chat_part(R"({"type": "image_url", "image_url": )" + jstr(pic) + "}")},
            {"chat video", chat, chat_part(R"({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAAAAA"}})")},
            {"chat picture in an earlier turn", chat,
             R"({"max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": )" + jstr(pic) +
                 R"(}}]}, {"role": "assistant", "content": "A grey square."}, {"role": "user", "content": "And now?"}]})"},
            {"messages image base64", "/v1/messages",
             R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": ")" +
                 base64(bmp(8)) + R"("}}, {"type": "text", "text": "What is this?"}]}]})"},
            {"messages image url", "/v1/messages",
             R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]}]})"},
            {"messages image file", "/v1/messages",
             R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "file", "file_id": "f"}}]}]})"},
            {"responses input_image", "/v1/responses",
             R"({"model": "x", "max_output_tokens": 8, "input": [{"role": "user", "content": [{"type": "input_text", "text": "Describe it."}, {"type": "input_image", "image_url": )" +
                 jstr(pic) + R"(, "detail": "auto"}]}]})"},
            {"responses file_id", "/v1/responses", R"({"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "file-123"}]}]})"},
            {"count_tokens with a picture", "/v1/messages/count_tokens",
             R"({"model": "x", "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": ")" +
                 base64(bmp(8)) + R"("}}]}]})"},
            {"apply-template with a picture", "/apply-template", chat_part(R"({"type": "image_url", "image_url": {"url": )" + jstr(pic) + "}}")},
        };
        for (const Case& c : cases) {
            const HttpResult x = rig.post(c.path, c.body);
            const std::string msg = error_message(x.body);
            ++refusals;
            expect(x.status == 400 && !msg.empty() &&
                       (msg.find("images") != std::string::npos || msg.find("Files API") != std::string::npos ||
                        msg.find("file_id") != std::string::npos || msg.find("image input is not enabled") != std::string::npos ||
                        msg.find("ffmpeg and ffprobe") != std::string::npos),
                   "%s: %s: HTTP %d %s", m, c.what, x.status, x.body.substr(0, 240).c_str());
        }
        expect(rig.engine->counters().submitted == sub0, "%s: no picture reached the engine", m);

        // ---- the monitor keeps a refused picture request without the picture's base64
        {
            J list(rig.get("/api/monitor").body);
            bool found = false, short_form = true;
            for (const json::Value& rec : list["requests"].items()) {
                J d(rig.get("/api/monitor?id=" + std::string(rec["id"].as_string())).body);
                const std::string_view in = d["input"].as_string();
                if (in.find("data:image/bmp;base64,") == std::string_view::npos) continue;
                found = true;
                short_form = short_form && in.find("characters)") != std::string_view::npos && in.size() < 4000;
            }
            expect(found && short_form, "%s: monitor: pictures as a short note (found %d)", m, found);
        }

        // ---- a tool result with a picture a client's fetch tool read as text (Cline's fetch_web_content): as sent,
        //      nothing fetched, no note
        {
            const std::string url = "http://127.0.0.1:9/photo.jpg";   // the discard port: nothing may be fetched
            const std::string result = "URL: " + url + "\nContent-Type: image/jpeg\nSize: 18 bytes\n\n--- Content ---\n"
                                       "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD JFIF \xEF\xBF\xBD";
            const std::string args = R"({"requests":[{"url":")" + url + R"("}]})";
            const std::string req =
                R"({"max_tokens": 8, "reasoning_effort": "low", "tools": [{"type": "function", "function": {"name": "fetch_web_content", "parameters": {"type": "object", "properties": {"requests": {"type": "array"}}}}}], )"
                R"("messages": [{"role": "user", "content": "What is on the picture? fake:nocall"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "abcDEF123", "type": "function", "function": {"name": "fetch_web_content", "arguments": )" +
                jstr(args) + R"(}}]}, {"role": "tool", "tool_call_id": "abcDEF123", "content": )" + jstr(result) + "}]}";
            const HttpResult r = rig.post(chat, req);
            J t(rig.post("/apply-template", req).body);
            const std::string_view text = t["prompt"].as_string();
            expect(r.status == 200 && text.find(result) != std::string_view::npos && text.find("picture, not text") == std::string_view::npos &&
                       J(r.body)["usage"]["prompt_tokens"].as_int64() == t["token_count"].as_int64(),
                   "%s: a tool result with a picture read as text goes as sent (HTTP %d)", m, r.status);
        }

        // ---- text still works beside it
        const HttpResult ok = rig.post(chat, R"({"max_tokens": 8, "reasoning_effort": "low", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi fake:tokens=3"}]}]})");
        expect(ok.status == 200 && J(ok.body)["choices"][0]["message"]["content"].as_string().starts_with("Fake reply"),
               "%s: a text request after the refusals: HTTP %d", m, ok.status);
    }
    {
        auto tower = make_fake_tower(170, 4096);
        VisionConfig vc;
        vc.cache_mib = 1;
        Vision vision(vc, tower.get());
        Rig rig(tok, fo, {}, &vision);
        J md(rig.get("/v1/models").body);
        bool image_mod = false, video_mod = false;
        for (const json::Value& x : md["data"][0]["architecture"]["input_modalities"].items())
            if (x.as_string() == "image")
                image_mod = true;
            else if (x.as_string() == "video")
                video_mod = true;
        J props(rig.get("/props").body);
        expect(props["modalities"]["vision"].as_bool() && props["modalities"]["video"].as_bool() == vision.video() &&
                   video_mod == vision.video(),
               "vision enabled: video capability is advertised only when FFmpeg is available");
        const auto image_request = [](std::string_view url) {
            return R"({"max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": )" +
                   jstr(url) + R"(}}]}]})";
        };
        const HttpResult result = rig.post("/v1/chat/completions", image_request(pic));
        const auto seen = rig.engine->seen();
        const VisionStats stats = vision.stats();
        int64_t image_tokens = 0, row_breaks = 0, image_ends = 0;
        if (!seen.empty()) {
            image_tokens = std::count(seen.back().ids.begin(), seen.back().ids.end(), tok.special_id("[IMG]"));
            row_breaks = std::count(seen.back().ids.begin(), seen.back().ids.end(), tok.special_id("[IMG_BREAK]"));
            image_ends = std::count(seen.back().ids.begin(), seen.back().ids.end(), tok.special_id("[IMG_END]"));
        }
        expect(image_mod && result.status == 200 && !seen.empty() && image_tokens == static_cast<int64_t>(stats.tower_rows) &&
                   row_breaks > 0 && image_ends == 1 && stats.images_seen == 1 && stats.tower_calls == 1,
               "vision enabled: models advertises image and the data URL reaches the tower (%lld [IMG], %lld rows, %lld breaks, %lld ends; HTTP %d)",
               static_cast<long long>(image_tokens), static_cast<long long>(stats.tower_rows),
               static_cast<long long>(row_breaks), static_cast<long long>(image_ends), result.status);

        PictureServer picture_server(bmp(65));
        const bool picture_server_started = picture_server.start();
        expect(picture_server_started, "vision enabled: local HTTP picture server starts");
        if (picture_server_started) {
            const HttpResult remote = rig.post("/v1/chat/completions", image_request(picture_server.url()));
            const VisionStats remote_stats = vision.stats();
            expect(remote.status == 200 && picture_server.requests.load() == 1 && remote_stats.images_seen == 2 &&
                       remote_stats.tower_calls == 2 && remote_stats.fetch.downloads == 1,
                   "vision enabled: http image_url is fetched, decoded and sent through the tower (HTTP %d, requests %d, downloads %llu, calls %llu)",
                   remote.status, picture_server.requests.load(), static_cast<unsigned long long>(remote_stats.fetch.downloads),
                   static_cast<unsigned long long>(remote_stats.tower_calls));
        }

        if (vision.video()) {
            std::string video_bytes;
            const std::filesystem::path clip =
                std::filesystem::path(repo) / "tests" / "media" / "data" / "clip_160x120.mp4";
            const bool loaded = read_file(clip.string(), video_bytes);
            expect(loaded, "vision enabled: test video fixture is readable");
            if (loaded) {
                const std::string data = "data:video/mp4;base64," + base64(video_bytes);
                const std::string request =
                    R"({"max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "text", "text": "Summarize this clip."}, {"type": "video_url", "video_url": {"url": )" +
                    jstr(data) + R"(}}]}]})";
                const HttpResult video_response = rig.post("/v1/chat/completions", request);
                const auto video_seen = rig.engine->seen();
                const VisionStats video_stats = vision.stats();
                int video_image_ends = 0;
                if (!video_seen.empty())
                    video_image_ends = static_cast<int>(
                        std::count(video_seen.back().ids.begin(), video_seen.back().ids.end(), tok.special_id("[IMG_END]")));
                expect(video_response.status == 200 && !video_seen.empty() && video_image_ends >= 2 &&
                           video_stats.videos_seen == 1 && video_stats.spans >= 2 && video_stats.tower_rows > 0,
                       "vision enabled: sampled video frames become timestamped Mistral image spans (HTTP %d, %d frames, %llu rows)",
                       video_response.status, video_image_ends, static_cast<unsigned long long>(video_stats.tower_rows));
            }
        } else {
            const HttpResult video = rig.post(
                "/v1/chat/completions",
                R"({"max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]}]})");
            expect(video.status == 400 && error_message(video.body).find("ffmpeg and ffprobe") != std::string::npos,
                   "vision enabled: video without FFmpeg is refused clearly");
        }
    }
    clock.report("vision", "text-only refusals: " + std::to_string(refusals) +
                               "; Mistral data-URL and HTTP image tower paths");
}

}  // namespace fp4::server::test
