// vision.cpp - the server's media path (vision.h): sources to bytes (http(s) URLs through fetch.h), pictures in tool
// results (tool_images.h), sampled video frames, widened prompts, the embedding cache (one arena of rows, first-fit
// blocks, LRU entries, blocks refcounted so a running request keeps its rows), the tower worker, and the CPU fake.
#include "src/server/vision.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "src/chat/hash.h"
#include "src/server/util.h"

namespace fp4::server {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

uint16_t to_bf16(float f) {   // round to nearest even, as torch's .to(bfloat16) (no NaN here)
    uint32_t u = std::bit_cast<uint32_t>(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// ------------------------------------------------------------------------------------------------ sources

struct Source {
    enum Kind : uint8_t { none, data_url, base64, remote, local, file_id, other } kind = none;
    std::string_view text;   // the URL, or the base64 data
};

bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        char c = s[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != prefix[i]) return false;
    }
    return true;
}

Source classify(std::string_view url) {
    size_t lead = 0;
    while (lead < url.size() && (url[lead] == ' ' || url[lead] == '\t' || url[lead] == '\r' || url[lead] == '\n')) ++lead;
    url.remove_prefix(lead);
    if (starts_with_ci(url, "data:")) return {Source::data_url, url};
    if (starts_with_ci(url, "http://") || starts_with_ci(url, "https://")) return {Source::remote, url};
    if (starts_with_ci(url, "file:") || url.starts_with('/') || url.starts_with('\\') || url.starts_with('.') ||
        (url.size() > 2 && url[1] == ':' && (url[2] == '\\' || url[2] == '/')))
        return {Source::local, url};
    return {Source::other, url};
}

// Where a content part keeps its picture or video, in any of the three families' shapes: OpenAI chat
// (`image_url: {url}` or a string), Responses (`input_image` with `image_url` a string, or `file_id`), Anthropic
// (`source: {type: base64 | url | file}`; dialects.cpp rewrites those as image_url already), and the bare `image` /
// `video` keys some clients send.
Source find_source(const json::Value& part) {
    const auto url_of = [](const json::Value& v) -> std::string_view {
        if (v.is_string()) return v.as_string();
        if (v.is_object() && v["url"].is_string()) return v["url"].as_string();
        return {};
    };
    const std::string_view type = part["type"].as_string();
    for (std::string_view key : {type, std::string_view("image_url"), std::string_view("video_url"),
                                 std::string_view("url"), std::string_view("image"), std::string_view("video")}) {
        if (key.empty()) continue;
        if (const std::string_view u = url_of(part[key]); !u.empty()) return classify(u);
    }
    for (const json::Value* src : {&part["source"], &part[type]["source"]}) {
        if (!src->is_object()) continue;
        const std::string_view t = (*src)["type"].as_string();
        if (t == "base64") return {Source::base64, (*src)["data"].as_string()};
        if (t == "url") return classify((*src)["url"].as_string());
        if (t == "file") return {Source::file_id, {}};
    }
    if (part["file_id"].is_string() || part[type]["file_id"].is_string()) return {Source::file_id, {}};
    return {};
}

// ------------------------------------------------------------------------------------------------ the cache

// One arena of rows, handed out first-fit. Blocks give their rows back when the last owner lets go, on whatever
// thread that is (the engine's launch thread when a request completes): one short lock.
struct RowPool {
    std::shared_ptr<uint16_t> memory;
    int64_t rows = 0;
    std::mutex mu;
    std::map<int64_t, int64_t> free;   // first row -> rows
    int64_t used = 0;

    bool take(int64_t n, int64_t& first) {
        for (auto it = free.begin(); it != free.end(); ++it) {
            if (it->second < n) continue;
            first = it->first;
            const int64_t rest = it->second - n;
            free.erase(it);
            if (rest > 0) free.emplace(first + n, rest);
            used += n;
            return true;
        }
        return false;
    }
    void give(int64_t first, int64_t n) {
        used -= n;
        auto it = free.emplace(first, n).first;
        if (auto next = std::next(it); next != free.end() && it->first + it->second == next->first) {
            it->second += next->second;
            free.erase(next);
        }
        if (it != free.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second == it->first) {
                prev->second += it->second;
                free.erase(it);
            }
        }
    }
};

struct RowBlock {
    std::shared_ptr<RowPool> pool;
    int64_t first = 0, rows = 0;
    uint16_t* data = nullptr;
    RowBlock() = default;
    RowBlock(const RowBlock&) = delete;
    RowBlock& operator=(const RowBlock&) = delete;
    ~RowBlock() {
        if (!pool || rows == 0) return;
        std::lock_guard lock(pool->mu);
        pool->give(first, rows);
    }
};

// Entries by span hash, newest first. An entry whose block a request still holds is never chosen for eviction:
// dropping it would free nothing.
class RowCache {
public:
    explicit RowCache(std::shared_ptr<RowPool> pool) : pool_(std::move(pool)) {}

    std::shared_ptr<RowBlock> find(uint64_t key) {
        std::lock_guard lock(mu_);
        const auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second.at);
        return it->second.block;
    }

    // A block of `n` rows, evicting entries no request holds, oldest first. Null when there is no room even then.
    std::shared_ptr<RowBlock> allocate(int64_t n) {
        std::lock_guard lock(mu_);
        for (;;) {
            int64_t first = 0;
            bool ok;
            {
                std::lock_guard plock(pool_->mu);
                ok = pool_->take(n, first);
            }
            if (ok) {
                auto b = std::make_shared<RowBlock>();
                b->pool = pool_;
                b->first = first;
                b->rows = n;
                b->data = pool_->memory.get() + first * kVisionWidth;
                return b;
            }
            auto victim = lru_.end();
            for (auto it = lru_.end(); it != lru_.begin();) {
                --it;
                if (map_[*it].block.use_count() == 1) {
                    victim = it;
                    break;
                }
            }
            if (victim == lru_.end()) {
                ++full_;
                return nullptr;
            }
            const auto m = map_.find(*victim);
            std::shared_ptr<RowBlock> drop = std::move(m->second.block);
            cached_rows_ -= drop->rows;
            map_.erase(m);
            lru_.erase(victim);
            ++evictions_;
            drop.reset();   // its rows go back to the pool here (pool_->mu is not held)
        }
    }

    // The block now cached under `key`: `b`, or the one another request put there first.
    std::shared_ptr<RowBlock> insert(uint64_t key, std::shared_ptr<RowBlock> b) {
        std::lock_guard lock(mu_);
        if (const auto it = map_.find(key); it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second.at);
            return it->second.block;
        }
        lru_.push_front(key);
        cached_rows_ += b->rows;
        map_.emplace(key, Entry{b, lru_.begin()});
        return b;
    }

    void stats(VisionStats& s) {
        std::lock_guard lock(mu_);
        s.entries = map_.size();
        s.rows_cached = static_cast<uint64_t>(cached_rows_);
        s.evictions = evictions_;
        s.cache_full = full_;
        std::lock_guard plock(pool_->mu);
        s.rows_held = static_cast<uint64_t>(pool_->used);
        s.rows_capacity = static_cast<uint64_t>(pool_->rows);
    }

private:
    struct Entry {
        std::shared_ptr<RowBlock> block;
        std::list<uint64_t>::iterator at;
    };
    std::shared_ptr<RowPool> pool_;
    std::mutex mu_;
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, Entry> map_;
    int64_t cached_rows_ = 0;
    uint64_t evictions_ = 0, full_ = 0;
};

// ------------------------------------------------------------------------------------------------ the worker

// The tower runs on this one thread (the GPU tower's stream and workspace stay on it); a connection thread
// hands it a task and waits.
class TowerWorker {
public:
    explicit TowerWorker(TowerBackend& tower) : tower_(tower) {
        thread_ = std::thread([this] { loop(); });
    }
    ~TowerWorker() {
        {
            std::lock_guard lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    TowerWorker(const TowerWorker&) = delete;
    TowerWorker& operator=(const TowerWorker&) = delete;

    Result<void> run(const float* patches, std::span<const media::Grid> grids, std::span<uint16_t* const> out) {
        Task t{patches, grids, out, {}, false};
        {
            std::lock_guard lock(mu_);
            queue_.push_back(&t);
        }
        cv_.notify_all();
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return t.done; });
        return std::move(t.result);
    }

private:
    struct Task {
        const float* patches;
        std::span<const media::Grid> grids;
        std::span<uint16_t* const> out;
        Result<void> result;
        bool done;
    };
    void loop() {
#ifdef _WIN32
        SetThreadDescription(GetCurrentThread(), L"vision tower");
#else
        sys::name_thread("vision tower");
#endif
        for (;;) {
            Task* t = nullptr;
            {
                std::unique_lock lock(mu_);
                cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty()) return;
                t = queue_.front();
                queue_.pop_front();
            }
            Result<void> r = tower_.encode(t->patches, t->grids, t->out);
            {
                std::lock_guard lock(mu_);
                t->result = std::move(r);
                t->done = true;
            }
            cv_.notify_all();
        }
    }

    TowerBackend& tower_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Task*> queue_;
    bool stop_ = false;
    std::thread thread_;
};

// ------------------------------------------------------------------------------------------------ the fake tower

class FakeTower final : public TowerBackend {
public:
    FakeTower(int64_t rows, int64_t max_patch_rows)
        : rows_(std::max<int64_t>(rows, 1)), max_patch_rows_(max_patch_rows),
          arena_(new uint16_t[static_cast<size_t>(rows_) * kVisionWidth](), std::default_delete<uint16_t[]>()) {}

    std::shared_ptr<uint16_t> arena() const override { return arena_; }
    int64_t arena_rows() const override { return rows_; }
    int64_t max_patch_rows() const override { return max_patch_rows_; }
    std::string describe() const override { return "fake (CPU)"; }

    // Merged row r of a grid takes its four patch rows (the 2 x 2 window, media.h), so the rows follow the pixels.
    Result<void> encode(const float* patches, std::span<const media::Grid> grids, std::span<uint16_t* const> out) override {
        if (grids.size() != out.size()) return fail("fake tower: {} grids, {} outputs", grids.size(), out.size());
        int64_t total = 0;
        for (const media::Grid& g : grids) {
            if (g.t != 1 || g.h < 2 || g.w < 2 || g.h % 2 || g.w % 2) return fail("fake tower: grid {}x{}x{}", g.t, g.h, g.w);
            total += int64_t{g.h} * g.w;
        }
        if (total > max_patch_rows_) return fail("fake tower: {} patch rows, at most {}", total, max_patch_rows_);
        const float* p = patches;
        for (size_t i = 0; i < grids.size(); ++i) {
            const int64_t n = int64_t{grids[i].h} * grids[i].w / 4;
            for (int64_t r = 0; r < n; ++r) {
                const float* q = p + r * 4 * media::kMistralRowValues;
                uint16_t* y = out[i] + r * kVisionWidth;
                for (int c = 0; c < kVisionWidth; ++c) {
                    const int a = c % media::kMistralRowValues, b = (c * 7 + 3) % media::kMistralRowValues;
                    y[c] = to_bf16(0.5f * q[a] - 0.25f * q[media::kMistralRowValues + b] +
                                   0.125f * q[3 * media::kMistralRowValues + a] +
                                   0.001f * static_cast<float>(r % 97));
                }
            }
            p += int64_t{grids[i].h} * grids[i].w * media::kMistralRowValues;
        }
        return {};
    }

private:
    int64_t rows_, max_patch_rows_;
    std::shared_ptr<uint16_t> arena_;
};

std::string part_name(chat::MediaKind kind, size_t nth) {
    return std::string(kind == chat::MediaKind::image ? "image " : "video ") + std::to_string(nth) + " of the request";
}

}  // namespace

std::unique_ptr<TowerBackend> make_fake_tower(int64_t arena_rows, int64_t max_patch_rows) {
    return std::make_unique<FakeTower>(arena_rows, max_patch_rows);
}

uint64_t span_hash(int kind, uint64_t content, const media::Grid& grid, int32_t group, int64_t frame0, int64_t frame1) {
    const uint64_t words[8] = {content,
                               static_cast<uint64_t>(kind),
                               static_cast<uint64_t>(grid.t),
                               static_cast<uint64_t>(grid.h),
                               static_cast<uint64_t>(grid.w),
                               static_cast<uint64_t>(group),
                               static_cast<uint64_t>(frame0),
                               static_cast<uint64_t>(frame1)};
    return chat::hash64(words, sizeof words);
}

// ------------------------------------------------------------------------------------------------ Vision

struct Vision::Impl {
    VisionConfig cfg;
    TowerBackend* tower = nullptr;
    bool images = false, video = false;
    std::shared_ptr<RowPool> pool;
    std::unique_ptr<RowCache> cache;
    std::unique_ptr<TowerWorker> worker;
    std::unique_ptr<UrlFetcher> fetcher;   // null: --no-image-fetch (or no images)

    // Plans by content: a resent video needs no ffmpeg run when all its frames are cached (images: a header read).
    struct Plan {
        media::Grid grid;
        std::vector<int64_t> frames;
        std::vector<std::string> stamps;
    };
    std::mutex memo_mu;
    std::list<uint64_t> memo_lru;
    std::unordered_map<uint64_t, std::pair<Plan, std::list<uint64_t>::iterator>> memo;
    static constexpr size_t kMemo = 256;

    mutable std::mutex stats_mu;
    VisionStats st;

    media::MistralImageOptions image_options() const {
        media::MistralImageOptions o;
        o.max_pixels = cfg.image_max_pixels;
        return o;
    }

    media::VideoOptions video_options() const {
        media::VideoOptions o;
        const int64_t capacity = cfg.cache_mib * 1024 * 1024 / (kVisionWidth * sizeof(uint16_t));
        const int64_t rows_per_frame =
            std::max<int64_t>(1, cfg.image_max_pixels / (media::kMistralFactor * media::kMistralFactor));
        o.max_frames = static_cast<int>(std::clamp<int64_t>(capacity / rows_per_frame, 4, 32));
        const int64_t pixels_per_frame =
            std::min(cfg.image_max_pixels, std::max<int64_t>(media::kMistralFactor * media::kMistralFactor,
                                                             capacity / o.max_frames * media::kMistralFactor *
                                                                 media::kMistralFactor));
        o.max_video_tokens = static_cast<int>(std::max<int64_t>(1, pixels_per_frame /
                                                                       (media::kFactor * media::kFactor)));
        o.max_pixels = pixels_per_frame * o.max_frames;
        return o;
    }

    bool memo_find(uint64_t key, Plan& out) {
        std::lock_guard lock(memo_mu);
        const auto it = memo.find(key);
        if (it == memo.end()) return false;
        memo_lru.splice(memo_lru.begin(), memo_lru, it->second.second);
        out = it->second.first;
        return true;
    }
    void memo_put(uint64_t key, const Plan& p) {
        std::lock_guard lock(memo_mu);
        if (memo.contains(key)) return;
        memo_lru.push_front(key);
        memo.emplace(key, std::make_pair(p, memo_lru.begin()));
        if (memo.size() > kMemo) {
            memo.erase(memo_lru.back());
            memo_lru.pop_back();
        }
    }

    // The bytes at an http(s) URL, the exact text as the key (blanks around it are not part of a URL).
    Result<FetchedBytes> remote(std::string_view url) const {
        while (!url.empty() && (url.back() == ' ' || url.back() == '\t' || url.back() == '\r' || url.back() == '\n'))
            url.remove_suffix(1);
        return fetcher->get(url);
    }

    // A tool result's picture (tool_images.h): fetched, and one the tower takes; else why not. The plan goes into the
    // memo prepare() reads, so a history resent every round costs a hash of the bytes, not a probe (an ffprobe run for
    // WebP and the like).
    std::string check_picture(std::string_view url) {
        auto r = remote(url);
        if (!r) return r.error().message;
        const std::vector<uint8_t>& b = **r;
        const uint64_t content = chat::hash64(b.data(), b.size());   // an image's memo key, as in prepare()
        Plan plan;
        if (memo_find(content, plan)) return {};
        auto size = media::probe_image(std::span<const uint8_t>(b.data(), b.size()));
        if (!size) return "the answer is not a picture this server reads (" + size.error().message + ")";
        auto ip = media::plan_mistral_image(size->width, size->height, image_options());
        if (!ip) return ip.error().message;
        plan.grid = ip->grid;
        memo_put(content, plan);
        return {};
    }

    // The bytes of one part, or a refusal that says what is accepted.
    bool fetch(const json::Value& part, const std::string& name, std::vector<uint8_t>& bytes, VisionError& err) {
        const Source s = find_source(part);
        const auto refuse = [&](std::string why) {
            err = {400, name + ": " + why, "invalid_image"};
            return false;
        };
        const std::string how = fetcher ? "send it inline as a data: URL (data:image/png;base64,...), as a base64 "
                                           "source or as an http(s) URL"
                                         : "send it inline as a data: URL (data:image/png;base64,...) or as a base64 source";
        switch (s.kind) {
            case Source::data_url: {
                auto d = media::parse_data_url(s.text);
                if (!d) return refuse("the data: URL could not be read: " + d.error().message);
                bytes = std::move(d->bytes);
                break;
            }
            case Source::base64: {
                auto d = media::decode_base64(s.text);
                if (!d) return refuse("the base64 data could not be read: " + d.error().message);
                bytes = std::move(*d);
                break;
            }
            case Source::remote: {
                if (!fetcher)
                    return refuse("remote URLs (http, https) are not fetched by this server (it was started with "
                                  "--no-image-fetch); " + how);
                auto r = remote(s.text);
                if (!r) return refuse("the URL could not be fetched: " + r.error().message);
                bytes.assign((*r)->begin(), (*r)->end());
                break;
            }
            case Source::local:
                return refuse("local files are not read by this server; " + how);
            case Source::file_id:
                return refuse("file ids need stored files, and this server keeps none; " + how);
            case Source::other: {
                const std::string_view t = s.text.substr(0, std::min<size_t>(s.text.size(), 24));
                return refuse(std::string(fetcher ? "only data: URLs, http(s) URLs and base64 sources are accepted"
                                                  : "only data: URLs and base64 sources are accepted") +
                              ", not '" + std::string(t) + (s.text.size() > 24 ? "...'" : "'") + "'; " + how);
            }
            case Source::none:
                return refuse("no picture or video data found in the part; " + how);
        }
        if (bytes.empty()) return refuse("the data is empty");
        return true;
    }
};

Vision::Vision(const VisionConfig& cfg, TowerBackend* tower) : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    m.cfg = cfg;
    m.tower = cfg.enabled ? tower : nullptr;
    m.images = m.tower != nullptr;
    m.video = m.images && media::ffmpeg_available();
    m.st.images = m.images;
    m.st.video = m.video;
    if (!m.images) return;
    m.st.image_fetch = cfg.image_fetch;
    if (cfg.image_fetch) m.fetcher = std::make_unique<UrlFetcher>(cfg.fetch);
    m.st.tower = m.tower->describe();
    m.pool = std::make_shared<RowPool>();
    m.pool->memory = m.tower->arena();
    m.pool->rows = m.tower->arena_rows();
    m.pool->free.emplace(0, m.pool->rows);
    m.cache = std::make_unique<RowCache>(m.pool);
    m.worker = std::make_unique<TowerWorker>(*m.tower);
}

Vision::~Vision() = default;

bool Vision::images() const noexcept { return impl_->images; }
bool Vision::video() const noexcept { return impl_->video; }
bool Vision::image_fetch() const noexcept { return impl_->fetcher != nullptr; }

json::Value Vision::attach_tool_images(const json::Value& root, JsonStore& store) {
    Impl& m = *impl_;
    if (!m.fetcher) return root;
    ToolImageCount n;
    const json::Value out = fp4::server::attach_tool_images(
        root, [&](std::string_view url) { return m.check_picture(url); }, store, &n);
    if (n.attached + n.failed > 0) {
        std::lock_guard lock(m.stats_mu);
        m.st.tool_images += n.attached;
        m.st.tool_image_failures += n.failed;
    }
    return out;
}

bool Vision::prepare(chat::Prompt& prompt, const text::Tokenizer& tok, MediaBatch& batch, VisionError& err) {
    Impl& m = *impl_;
    batch.clear();
    if (prompt.media.empty()) return true;
    const auto t0 = Clock::now();
    if (!m.images) {
        err = {400, "images and video are not served: this server was started without vision (--no-vision)", "invalid_image"};
        return false;
    }
    size_t n_images = 0, n_videos = 0;
    batch.items.resize(prompt.media.size());
    std::vector<chat::MediaShape> shapes(prompt.media.size());
    for (size_t k = 0; k < prompt.media.size(); ++k) {
        const chat::Media& part = prompt.media[k];
        MediaItem& it = batch.items[k];
        it.kind = part.kind;
        const bool image = part.kind == chat::MediaKind::image;
        const std::string name = part_name(part.kind, image ? ++n_images : ++n_videos);
        if (!image) {
            if (!m.video) {
                err = {400, name + ": video requires ffmpeg and ffprobe on the server PATH", "invalid_image"};
                return false;
            }
        }
        if (!m.fetch(part.value, name, it.bytes, err)) return false;
        it.content = chat::hash64(it.bytes.data(), it.bytes.size());
        const uint64_t memo_key = it.content ^ (image ? 0 : 0x9E3779B97F4A7C15ull);
        Impl::Plan plan;
        if (!m.memo_find(memo_key, plan)) {
            if (image) {
                auto size = media::probe_image(it.bytes);
                if (!size) {
                    err = {400, name + ": the picture could not be read: " + size.error().message, "invalid_image"};
                    return false;
                }
                auto ip = media::plan_mistral_image(size->width, size->height, m.image_options());
                if (!ip) {
                    err = {400, name + ": " + ip.error().message, "invalid_image"};
                    return false;
                }
                plan.grid = ip->grid;
            } else {
                auto video = media::plan_mistral_video_bytes(it.bytes, m.video_options(), m.image_options());
                if (!video) {
                    err = {400, name + ": the video could not be read: " + video.error().message, "invalid_image"};
                    return false;
                }
                plan.grid = video->image.grid;
                plan.frames = video->sampling.frame_indices;
                for (double timestamp : video->timestamps) plan.stamps.push_back(media::timestamp_text(timestamp));
            }
            m.memo_put(memo_key, plan);
        }
        it.grid = plan.grid;
        it.frames = std::move(plan.frames);
        it.stamps = std::move(plan.stamps);
        if (it.grid.h % 2 || it.grid.w % 2 || it.grid.h < 2 || it.grid.w < 2 || it.grid.t != 1) {
            err = {500, name + ": the media side gave an unexpected grid", "server_error"};
            return false;
        }
        if (image) {
            shapes[k] = {1, it.grid.h / 2, it.grid.w / 2, {}};
        } else {
            if (it.frames.empty() || it.frames.size() != it.stamps.size() ||
                it.frames.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                err = {500, name + ": the video plan has inconsistent sampled frames", "server_error"};
                return false;
            }
            shapes[k] = {static_cast<int32_t>(it.frames.size()), it.grid.h / 2, it.grid.w / 2, it.stamps};
        }
    }
    std::string why;
    if (!chat::expand_mistral_media(prompt, shapes, tok, batch.spans, &why)) {
        err = {500, why, "server_error"};
        return false;
    }
    batch.keys.reserve(batch.spans.size());
    for (const chat::MediaSpan& s : batch.spans) {
        const MediaItem& it = batch.items[s.media];
        const bool image = it.kind == chat::MediaKind::image;
        batch.keys.push_back(image ? span_hash(0, it.content, it.grid, 0, -1, -1)
                                   : span_hash(1, it.content, it.grid, static_cast<int32_t>(s.group),
                                               it.frames[s.group], -1));
        batch.rows += int64_t{s.gh} * s.gw;
    }
    std::lock_guard lock(m.stats_mu);
    ++m.st.requests;
    m.st.images_seen += n_images;
    m.st.videos_seen += n_videos;
    m.st.spans += batch.spans.size();
    m.st.prepare_ms += ms_since(t0);
    return true;
}

bool Vision::rows(MediaBatch& batch, std::vector<MediaRows>& out, VisionError& err, bool cache) {
    Impl& m = *impl_;
    out.clear();
    if (batch.spans.empty()) return true;
    if (!m.images) {
        err = {400, "images and video are not served by this server", "invalid_image"};
        return false;
    }
    const int64_t cap = m.pool->rows;
    if (batch.rows > cap) {
        err = {400,
               "the request's images and videos need " + std::to_string(batch.rows) + " tower rows (" +
                   std::to_string((batch.rows * kVisionWidth * 2 + (1 << 20) - 1) >> 20) +
                   " MiB), more than the embedding cache holds (" + std::to_string(cap) +
                   " rows): send fewer or smaller pictures, or start the server with a larger --image-cache-mib",
               "context_length_exceeded"};
        return false;
    }
    const size_t n = batch.spans.size();
    std::vector<std::shared_ptr<RowBlock>> blocks(n);
    uint64_t hits = 0, misses = 0, calls = 0, made = 0;
    double tower_ms = 0, prep_ms = 0;
    for (size_t s = 0; s < n; ++s) {
        if (cache) blocks[s] = m.cache->find(batch.keys[s]);
        if (blocks[s]) ++hits;
        else ++misses;
    }
    const auto account = [&] {
        std::lock_guard lock(m.stats_mu);
        m.st.cache_hits += hits;
        m.st.cache_misses += misses;
        m.st.tower_calls += calls;
        m.st.tower_rows += made;
        m.st.tower_ms += tower_ms;
        m.st.prepare_ms += prep_ms;
    };
    size_t n_images = 0, n_videos = 0;
    for (size_t k = 0; k < batch.items.size(); ++k) {
        MediaItem& it = batch.items[k];
        const bool image = it.kind == chat::MediaKind::image;
        const std::string name = part_name(it.kind, image ? ++n_images : ++n_videos);
        std::vector<size_t> missing;   // spans of this item, in group order
        for (size_t s = 0; s < n; ++s)
            if (batch.spans[s].media == k && !blocks[s]) missing.push_back(s);
        if (missing.empty()) continue;
        // Decode only on cache misses, after the request's total row count has been checked.
        const auto tp = Clock::now();
        media::MistralPatches picture;
        std::shared_ptr<media::MistralVideoPatches> video;
        const float* patches = nullptr;
        media::Grid g;
        if (image) {
            auto img = media::decode_image(it.bytes);
            if (!img) {
                err = {400, name + ": the picture could not be decoded: " + img.error().message, "invalid_image"};
                account();
                return false;
            }
            auto processed = media::preprocess_mistral_image(*img, m.image_options());
            if (!processed) {
                err = {400, name + ": " + processed.error().message, "invalid_image"};
                account();
                return false;
            }
            picture = std::move(*processed);
            g = picture.grid;
            patches = picture.values.get();
        } else {
            if (!video) {
                auto processed =
                    media::preprocess_mistral_video_bytes(it.bytes, m.video_options(), m.image_options());
                if (!processed) {
                    err = {400, name + ": the video could not be decoded: " + processed.error().message,
                           "invalid_image"};
                    account();
                    return false;
                }
                video = std::make_shared<media::MistralVideoPatches>(std::move(*processed));
            }
            g = video->image.grid;
            patches = video->values.get();
        }
        prep_ms += ms_since(tp);
        if (g.t != it.grid.t || g.h != it.grid.h || g.w != it.grid.w ||
            (image && picture.rows != int64_t{g.t} * g.h * g.w) ||
            (!image && (video->frame_indices != it.frames || video->timestamps.size() != it.frames.size() ||
                        video->rows_per_frame != int64_t{g.h} * g.w))) {
            err = {500, name + ": the decoded grid differs from the planned one", "server_error"};
            account();
            return false;
        }
        // Blocks for the missing spans, then the tower over runs of consecutive groups that fit one call.
        for (size_t s : missing) {
            blocks[s] = m.cache->allocate(int64_t{batch.spans[s].gh} * batch.spans[s].gw);
            if (!blocks[s]) {
                err = {503,
                       "the embedding cache is full with the images of running requests; retry when they are done "
                       "(or start the server with a larger --image-cache-mib)",
                       "server_busy"};
                account();
                return false;
            }
        }
        const int64_t per_group = int64_t{g.h} * g.w;   // patch rows of one image or frame group
        const int64_t per_call = std::max<int64_t>(1, m.tower->max_patch_rows() / per_group);
        if (per_group > m.tower->max_patch_rows()) {
            err = {400, name + " has " + std::to_string(per_group) + " patch rows, more than the tower takes (" +
                            std::to_string(m.tower->max_patch_rows()) + ")", "invalid_image"};
            account();
            return false;
        }
        std::vector<media::Grid> grids;
        std::vector<uint16_t*> outs;
        for (size_t i = 0; i < missing.size();) {
            const uint32_t g0 = batch.spans[missing[i]].group;
            grids.clear();
            outs.clear();
            size_t j = i;
            while (j < missing.size() && static_cast<int64_t>(j - i) < per_call &&
                   batch.spans[missing[j]].group == g0 + (j - i)) {
                grids.push_back({1, g.h, g.w});
                outs.push_back(blocks[missing[j]]->data);
                ++j;
            }
            const auto tt = Clock::now();
            Result<void> r = m.worker->run(patches + int64_t{g0} * per_group * media::kMistralRowValues, grids, outs);
            tower_ms += ms_since(tt);
            ++calls;
            if (!r) {
                err = {500, name + ": the vision tower failed: " + r.error().message, "server_error"};
                account();
                return false;
            }
            made += static_cast<uint64_t>(j - i) * static_cast<uint64_t>(per_group / 4);
            i = j;
        }
        if (cache)
            for (size_t s : missing) blocks[s] = m.cache->insert(batch.keys[s], std::move(blocks[s]));
    }
    account();
    out.reserve(n);
    for (size_t s = 0; s < n; ++s) {
        const chat::MediaSpan& sp = batch.spans[s];
        MediaRows r;
        r.cell = static_cast<int32_t>(sp.cell);
        r.gh = sp.gh;
        r.gw = sp.gw;
        r.key = batch.keys[s];
        r.rows = blocks[s]->data;
        r.owner = blocks[s];
        out.push_back(std::move(r));
    }
    return true;
}

VisionStats Vision::stats() const {
    VisionStats s;
    {
        std::lock_guard lock(impl_->stats_mu);
        s = impl_->st;
    }
    if (impl_->cache) impl_->cache->stats(s);
    if (impl_->fetcher) s.fetch = impl_->fetcher->stats();
    return s;
}

std::string Vision::stats_json() const {
    const VisionStats s = stats();
    std::string out;
    JsonOut j(out);
    j.obj().kv_bool("images", s.images).kv_bool("video", s.video).kv("tower", s.tower);
    j.kv_int("requests", static_cast<int64_t>(s.requests)).kv_int("images_seen", static_cast<int64_t>(s.images_seen));
    j.kv_int("videos_seen", static_cast<int64_t>(s.videos_seen)).kv_int("spans", static_cast<int64_t>(s.spans));
    j.kv_int("cache_hits", static_cast<int64_t>(s.cache_hits)).kv_int("cache_misses", static_cast<int64_t>(s.cache_misses));
    j.kv_int("evictions", static_cast<int64_t>(s.evictions)).kv_int("cache_full", static_cast<int64_t>(s.cache_full));
    j.kv_int("tower_calls", static_cast<int64_t>(s.tower_calls)).kv_int("tower_rows", static_cast<int64_t>(s.tower_rows));
    j.kv_num("tower_ms", round_to(s.tower_ms, 1)).kv_num("prepare_ms", round_to(s.prepare_ms, 1));
    j.kv_int("cache_entries", static_cast<int64_t>(s.entries)).kv_int("cache_rows", static_cast<int64_t>(s.rows_cached));
    j.kv_int("rows_in_use", static_cast<int64_t>(s.rows_held)).kv_int("rows_capacity", static_cast<int64_t>(s.rows_capacity));
    const auto i64 = [](uint64_t v) { return static_cast<int64_t>(v); };
    j.kv_bool("image_fetch", s.image_fetch).kv_int("tool_images", i64(s.tool_images));
    j.kv_int("tool_image_failures", i64(s.tool_image_failures)).kv_int("url_downloads", i64(s.fetch.downloads));
    j.kv_int("url_download_failures", i64(s.fetch.failures)).kv_int("url_bytes_downloaded", i64(s.fetch.bytes_downloaded));
    j.kv_num("url_download_ms", round_to(s.fetch.download_ms, 1)).kv_int("url_cache_hits", i64(s.fetch.hits));
    j.kv_int("url_cache_entries", i64(s.fetch.entries)).kv_int("url_cache_bytes", i64(s.fetch.bytes_cached));
    j.kv_int("url_cache_evictions", i64(s.fetch.evictions)).kv_int("url_failure_hits", i64(s.fetch.failure_hits));
    j.kv_int("url_failures_kept", i64(s.fetch.failures_kept));
    j.end_obj();
    return out;
}

}  // namespace fp4::server
