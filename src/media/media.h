// media.h - pictures and videos in, the vision tower's input out: decoding (stb_image; ffmpeg.exe as a child process
// for the rest), base64 and data: URLs, and image preprocessing for Qwen4 and Mistral 5 Nano. Rules:
// docs/spec/17-media-input.md.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::media {

inline constexpr int kPatch = 16;          // vision_config.patch_size
inline constexpr int kTemporalPatch = 2;   // vision_config.temporal_patch_size
inline constexpr int kMerge = 2;           // vision_config.spatial_merge_size
inline constexpr int kFactor = kPatch * kMerge;                               // sizes are multiples of 32
inline constexpr int kRowValues = 3 * kTemporalPatch * kPatch * kPatch;       // 1536 floats per patch row
inline constexpr int kRowsPerToken = kMerge * kMerge;                         // 4 patch rows per vision token

inline constexpr int kMistralPatch = 14;
inline constexpr int kMistralMerge = 2;
inline constexpr int kMistralFactor = kMistralPatch * kMistralMerge;
inline constexpr int kMistralRowValues = 3 * kMistralPatch * kMistralPatch;

// ------------------------------------------------------------------------------------------------ decoding

// 8-bit RGB, rows top to bottom, pixels interleaved R G B; upright (EXIF orientation applied) and opaque
// (transparent pixels composited onto white).
struct Image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
};

struct ImageSize {
    int width = 0;
    int height = 0;
};

struct DecodeLimits {
    int64_t max_pixels = 100'000'000;   // width x height of the picture as stored; larger ones are refused unread
    int max_side = 32768;
    bool allow_ffmpeg = true;           // formats stb_image cannot read (WebP, AVIF, HEIC, TIFF, ...) go to ffmpeg
    uint32_t timeout_ms = 20'000;       // for ffmpeg / ffprobe
};

// JPEG, PNG, BMP and GIF (first frame) with stb_image; anything else through ffmpeg.exe when it is on PATH.
Result<Image> decode_image(std::span<const uint8_t> bytes, const DecodeLimits& limits = {});
// The upright size without decoding the pixels (a header read; ffprobe for formats stb_image cannot read).
Result<ImageSize> probe_image(std::span<const uint8_t> bytes, const DecodeLimits& limits = {});

// Standard base64 (RFC 4648 section 4) with or without '=' padding; ASCII whitespace is skipped. URL-safe '-' '_'
// are accepted too.
Result<std::vector<uint8_t>> decode_base64(std::string_view text);

struct DataUrl {
    std::string mime;               // lower case, without parameters, e.g. "image/png"; "" if the URL names none
    std::vector<uint8_t> bytes;
};
// data:[<mime>][;param=value]*[;base64],<data>. Non-base64 data is percent-decoded.
Result<DataUrl> parse_data_url(std::string_view url);

// ------------------------------------------------------------------------------------------------ pictures

// Patches along time (t), height (h) and width (w), each 16 x 16 pixels (x 2 frames).
struct Grid {
    int t = 0;
    int h = 0;
    int w = 0;
};

struct ImageOptions {
    int64_t min_pixels = 65536;      // preprocessor_config.json size.shortest_edge
    int64_t max_pixels = 16777216;   // size.longest_edge; the server sets a smaller one
};

// Qwen2-VL's smart_resize: the size the picture is resized to (multiples of 32, pixels within [min, max], aspect
// kept). Fails for an aspect ratio above 200.
Result<ImageSize> smart_resize(int height, int width, int64_t min_pixels, int64_t max_pixels);

struct ImagePlan {
    Grid grid;
    int width = 0;    // the resized picture
    int height = 0;
    int64_t rows() const { return int64_t(grid.t) * grid.h * grid.w; }
    int64_t tokens() const { return rows() / kRowsPerToken; }   // <|image_pad|> tokens in the prompt
};
// The token count of a picture of this (upright) size, without its pixels.
Result<ImagePlan> plan_image(int width, int height, const ImageOptions& options = {});

// Rows of 1536 float32 values: [rows][channel 3][time 2][y 16][x 16]; rows walk the 2x2 merge windows in reading
// order, the four patches of a window in reading order inside it (= transformers' pixel_values).
struct Patches {
    std::unique_ptr<float[]> values;
    int64_t rows = 0;
    Grid grid;
    int width = 0;    // the resized picture or frames
    int height = 0;
    int64_t tokens() const { return rows / kRowsPerToken; }
    std::span<const float> span() const { return {values.get(), size_t(rows) * kRowValues}; }
};

Result<Patches> preprocess_image(const Image& image, const ImageOptions& options = {});
// The same into a caller's buffer (pinned memory, say) of at least plan.rows() x 1536 floats; plan from plan_image
// for this picture's size.
Result<void> write_image_patches(const Image& image, const ImagePlan& plan, std::span<float> out);

struct MistralImageOptions {
    int64_t max_pixels = 1540ll * 1540;
};

struct MistralImagePlan {
    Grid grid;
    int width = 0;
    int height = 0;
};

struct MistralPatches {
    std::unique_ptr<float[]> values;
    int64_t rows = 0;
    Grid grid;
    int width = 0;
    int height = 0;
    std::span<const float> span() const { return {values.get(), size_t(rows) * kMistralRowValues}; }
};

Result<MistralImagePlan> plan_mistral_image(int width, int height, const MistralImageOptions& options = {});
Result<MistralPatches> preprocess_mistral_image(const Image& image, const MistralImageOptions& options = {});
Result<void> write_mistral_image_patches(const Image& image, const MistralImagePlan& plan, std::span<float> out);

// ------------------------------------------------------------------------------------------------ videos

struct VideoInfo {
    int width = 0;            // of the decoded frames (rotation applied)
    int height = 0;
    int64_t frames = 0;       // packets of the first video stream (torchcodec's exact scan), less those an edit
                              // list discards (the decoder never delivers them)
    double fps = 0;           // frames / (end - begin) of the packet times; the header's average if that fails
    double duration = 0;      // end - begin, seconds
    std::vector<double> frame_times; // presentation time of each delivered frame, relative to the first packet
    int rotation = 0;         // degrees, from the display matrix
};

struct VideoOptions {
    double fps = 2.0;                 // frames sampled per second (Qwen3VLVideoProcessor.fps)
    int min_frames = 4;
    int max_frames = 768;
    int64_t min_pixels = 4096;        // video_preprocessor_config.json size.shortest_edge: all frames together
    int64_t max_pixels = 25165824;    // size.longest_edge: all frames together
    bool cap_pixels_per_frame = true; // qwen-vl-utils' per-frame cap (transformers' default from v5.22)
    int max_video_tokens = 768;       // the cap: tokens per frame
    int64_t max_input_pixels = 100'000'000;   // refuse frames larger than this
    uint32_t timeout_ms = 300'000;    // ffmpeg decoding the whole video
};

struct VideoPlan {
    std::vector<int64_t> frame_indices;   // sampled frames, in decode order
    std::vector<double> timestamps;       // seconds, one per temporal patch: the middle of its two frames
    Grid grid;                            // t = ceil(frames / 2)
    int width = 0;                        // resized frames
    int height = 0;
    int64_t rows() const { return int64_t(grid.t) * grid.h * grid.w; }
    int64_t tokens() const { return rows() / kRowsPerToken; }
    int64_t tokens_per_step() const { return int64_t(grid.h) * grid.w / kRowsPerToken; }   // per timestamp
};

struct VideoFrames {
    VideoPlan plan;
    VideoInfo info;
    std::vector<uint8_t> rgb;   // sampled, resized RGB frames, contiguous in plan order
    int missing_frames = 0;
};

struct MistralVideoPlan {
    VideoPlan sampling;
    MistralImagePlan image;
    std::vector<double> timestamps;   // seconds, one per sampled frame
    VideoInfo info;
};

struct MistralVideoPatches {
    MistralImagePlan image;                  // one still-image grid, shared by every sampled frame
    std::vector<int64_t> frame_indices;      // sampled source frames
    std::vector<double> timestamps;          // seconds, one per frame
    std::unique_ptr<float[]> values;         // frame-major [frame][rows_per_frame][588]
    int64_t rows_per_frame = 0;
    VideoInfo info;
    int missing_frames = 0;
};

// Qwen3-VL's video smart_resize for `frames` sampled frames.
Result<ImageSize> smart_resize_video(int frames, int height, int width, int64_t min_pixels, int64_t max_pixels);
// The all-frames pixel budget smart_resize_video gets (applies cap_pixels_per_frame).
int64_t video_pixel_budget(int frames, const VideoOptions& options);
std::vector<int64_t> sample_frame_indices(int64_t total_frames, double video_fps, const VideoOptions& options);
std::vector<double> frame_timestamps(std::span<const int64_t> indices, double video_fps);
// "<1.4 seconds>": the text before each temporal patch's <|vision_start|> (Python's "%.1f").
std::string timestamp_text(double seconds);

Result<VideoInfo> probe_video(std::string_view path, uint32_t timeout_ms = 30'000);
Result<VideoPlan> plan_video(const VideoInfo& info, const VideoOptions& options = {});

// Decodes the planned frames once, resized to VideoPlan::width x VideoPlan::height.
Result<VideoFrames> decode_video_frames(std::string_view path, const VideoOptions& options = {});
Result<VideoFrames> decode_video_frames_bytes(std::span<const uint8_t> bytes, const VideoOptions& options = {});
Result<MistralVideoPlan> plan_mistral_video(std::string_view path, const VideoOptions& video_options,
                                            const MistralImageOptions& image_options);
Result<MistralVideoPlan> plan_mistral_video_bytes(std::span<const uint8_t> bytes, const VideoOptions& video_options,
                                                  const MistralImageOptions& image_options);

struct VideoPatches {
    Patches patches;
    VideoPlan plan;
    VideoInfo info;
    int missing_frames = 0;   // sampled frames ffmpeg did not deliver, replaced by the last one that came
};
// Paths are UTF-8 and always local files (no URLs, no other ffmpeg protocols).
Result<VideoPatches> preprocess_video(std::string_view path, const VideoOptions& options = {});
// Bytes go through a temporary file.
Result<VideoPatches> preprocess_video_bytes(std::span<const uint8_t> bytes, const VideoOptions& options = {});
// The same sampled frames through Mistral's still-image processor; timestamps remain one per frame.
Result<MistralVideoPatches> preprocess_mistral_video(std::string_view path, const VideoOptions& video_options,
                                                     const MistralImageOptions& image_options);
Result<MistralVideoPatches> preprocess_mistral_video_bytes(std::span<const uint8_t> bytes,
                                                           const VideoOptions& video_options,
                                                           const MistralImageOptions& image_options);

// ffmpeg.exe and ffprobe.exe both found on PATH (looked up once).
bool ffmpeg_available();

}  // namespace fp4::media
