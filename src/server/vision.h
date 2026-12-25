// vision.h - images and videos on the server's side (docs/design/vision.md section 5): bytes from data: URLs, base64
// sources and http(s) URLs (fetch.h), pictures a client's fetch tool read as text in tool results (tool_images.h),
// src/media's decoding and preprocessing, the widened prompt (chat::expand_media), the embedding cache of tower rows
// (LRU by bytes, refcounted blocks of one arena), and the tower on a worker thread of its own. The tower is behind
// TowerBackend: src/vision on the GPU (gpu_tower.h, linked into nibbler.exe only) or a CPU fake for the tests and
// `nibbler --fake`.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/chat/chat.h"
#include "src/chat/media.h"
#include "src/gpu/result.h"
#include "src/json/json.h"
#include "src/media/media.h"
#include "src/nano/profile.h"
#include "src/server/engine_api.h"
#include "src/server/fetch.h"
#include "src/server/tool_images.h"
#include "src/text/tokenizer.h"

namespace fp4::server {

inline constexpr int kVisionWidth = profile::kDim;   // BF16 values in one encoder row: the text model's dim (Nano 3072, Flash 5632)
inline constexpr int kPatchValues = media::kPixtralRow;   // float32 values in one patch row (588)

struct VisionConfig {
    bool enabled = true;                    // --no-vision: no tower, today's memory and behaviour
    int image_size = media::kPixtralImageSize;   // --image-size: the longer side pictures are scaled down to (at most
                                                 // vision_encoder.max_image_size, 1540: 55 x 55 rows)
    int64_t cache_mib = 256;                // --image-cache-mib: the embedding cache, 2 kVisionWidth bytes per row (Nano 6 KiB, Flash 11)
    // --no-image-fetch turns it off: http(s) URLs in image and video parts are refused, and tool results that carry
    // a picture read as text stay as sent. On: both are fetched within `fetch`'s limits (the tests shorten them),
    // from public addresses only unless fetch.allow_private (--image-fetch-private).
    bool image_fetch = true;
    FetchLimits fetch;
};

// The tower as the server uses it. encode() is called on the vision worker thread only, one call at a time.
class TowerBackend {
public:
    virtual ~TowerBackend() = default;
    // The embedding cache's rows: [arena_rows()][2048] BF16 (device memory for the GPU tower). The pointer keeps the
    // memory alive, so blocks a request still holds stay valid after the server is gone.
    virtual std::shared_ptr<uint16_t> arena() const = 0;
    virtual int64_t arena_rows() const = 0;
    // Patch rows one encode() takes, all grids together.
    virtual int64_t max_patch_rows() const = 0;
    // Runs the encoder over `grids` (each t = 1: one picture) of `patches` (float32 [rows][kPatchValues] in host memory, the grids' rows one after the other) and writes the (h/2)*(w/2) output rows of
    // grid i, BF16, to out[i] (rows of arena()). Returns when they are written.
    virtual Result<void> encode(const float* patches, std::span<const media::Grid> grids,
                                std::span<uint16_t* const> out) = 0;
    virtual std::string describe() const = 0;
};

// A tower without a GPU (tests, `nibbler --fake`): host memory, and rows made from the patches by a fixed formula,
// so the same picture always gives the same rows and different pictures different ones.
std::unique_ptr<TowerBackend> make_fake_tower(int64_t arena_rows, int64_t max_patch_rows = 16384);

// The span hash of design section 4 (MediaRows::key; the engine derives the row keys from it), in one place: a 64-bit hash of the media's bytes (`content`) and its
// preprocessing result: the patch grid (t, h, w) and, for a video, the group number and the group's two frame
// indices. kind: 0 image, 1 video.
uint64_t span_hash(int kind, uint64_t content, const media::Grid& grid, int32_t group, int64_t frame0, int64_t frame1);

// One media part of a request, from its bytes to its plan.
struct MediaItem {
    chat::MediaKind kind = chat::MediaKind::image;
    std::vector<uint8_t> bytes;
    uint64_t content = 0;                         // hash of the bytes
    media::Grid grid;                             // patches: t (video groups), h, w
    std::vector<int64_t> frames;                  // a video: the sampled frame indices, padded to an even count
    std::vector<std::string> stamps;              // a video: "<1.4 seconds>" per group
    std::shared_ptr<media::VideoPatches> video;   // a video decoded while it was planned (else null)
};

// What prepare() found for one request and rows() needs.
struct MediaBatch {
    std::vector<MediaItem> items;           // one per Prompt::media entry
    std::vector<chat::MediaSpan> spans;     // in prompt order
    std::vector<uint64_t> keys;             // per span: span_hash
    int64_t rows = 0;                       // all spans together
    void clear() {
        items.clear();
        spans.clear();
        keys.clear();
        rows = 0;
    }
};

struct VisionError {
    int status = 400;
    std::string message;
    std::string code;
};

struct VisionStats {
    bool images = false, video = false, image_fetch = false;
    std::string tower;                       // TowerBackend::describe()
    uint64_t requests = 0, images_seen = 0, videos_seen = 0, spans = 0;
    uint64_t cache_hits = 0, cache_misses = 0, evictions = 0, cache_full = 0;
    uint64_t tower_calls = 0, tower_rows = 0;
    double tower_ms = 0, prepare_ms = 0;     // tower runs; fetching, decoding and preprocessing
    uint64_t entries = 0, rows_cached = 0, rows_held = 0, rows_capacity = 0;
    uint64_t tool_images = 0, tool_image_failures = 0;   // pictures in tool results: attached, left out (a note)
    FetchStats fetch;                        // the URL fetcher and its cache
};

class Vision {
public:
    // `tower` null, or `cfg.enabled` false: no images (requests with media are refused).
    Vision(const VisionConfig& cfg, TowerBackend* tower);
    ~Vision();
    Vision(const Vision&) = delete;
    Vision& operator=(const Vision&) = delete;

    bool images() const noexcept;
    bool video() const noexcept;         // images, and ffmpeg is on PATH
    bool image_fetch() const noexcept;   // images, and http(s) URLs are fetched (no --no-image-fetch)

    // Before the chat request is encoded (after dialects.h's rewrite): tool results that carry a picture a client's
    // fetch tool read as text get the picture as an image part (tool_images.h), each fetched now (and cached for
    // prepare()) and checked to be a picture the tower takes; one that is not keeps a note with the reason instead.
    // `root` itself when fetching is off or nothing changes; else a copy whose parts live in `store`.
    json::Value attach_tool_images(const json::Value& root, JsonStore& store);

    // Steps 2 to 4 of design section 5: the bytes of every media part of `prompt`, each picture's grid (from its
    // header) or video's plan, and the prompt widened. False with a status and a sentence for the client.
    bool prepare(chat::Prompt& prompt, const text::Tokenizer& tok, MediaBatch& batch, VisionError& err);
    // Steps 6 and 7: the rows of every span, from the cache or from the tower (decoding the pictures that missed).
    // `out` is in span order; its owners keep the rows alive. cache false (the request's cache_prompt): the tower runs
    // for every span and its rows are not kept in the cache (their block is freed when the request lets go of it).
    bool rows(MediaBatch& batch, std::vector<MediaRows>& out, VisionError& err, bool cache = true);

    VisionStats stats() const;
    std::string stats_json() const;   // for /metrics

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::server
