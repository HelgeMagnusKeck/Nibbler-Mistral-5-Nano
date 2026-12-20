// internal.h - the pieces of the media component its files share and its tests reach directly: the resize, the patch
// layout, EXIF orientation, alpha compositing and the child-process runner for ffmpeg. Not for other components.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/gpu/result.h"
#include "src/media/media.h"

namespace fp4::media::detail {

// Threads the resize and the patch writer may use (default 8); tests set 1 to measure what threads buy.
void set_max_threads(int threads);
int max_threads();

// Splits [0, n) into contiguous ranges over up to `threads` threads, the calling one included.
template <class F>
void parallel_ranges(int n, int threads, F&& f) {
    threads = std::max(1, std::min(threads, n));
    if (threads == 1) {
        if (n > 0) f(0, n);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(size_t(threads - 1));
    const int per = (n + threads - 1) / threads;
    for (int t = 1; t < threads; ++t) {
        const int lo = t * per, hi = std::min(n, lo + per);
        if (lo >= hi) break;
        pool.emplace_back([&f, lo, hi] { f(lo, hi); });
    }
    f(0, std::min(n, per));
    for (auto& th : pool) th.join();
}

// --- resize.cpp: torchvision's resize of uint8 pictures, BICUBIC with antialias (ATen's separable CPU kernel):
// width first, then height, int16 fixed-point weights, each pass rounded and clamped to uint8. Interleaved RGB.
void resize_rgb(const uint8_t* src, int src_w, int src_h, uint8_t* dst, int dst_w, int dst_h);

// The weights of one pass, as ATen computes them for (in_size -> out_size). Exposed for the tests.
struct ResizeTaps {
    int precision = 0;              // fixed-point bits of the weights
    int stride = 0;                 // weights per output index (zero padded)
    std::vector<int32_t> first;     // first input index per output index
    std::vector<int32_t> count;     // taps actually used per output index
    std::vector<int16_t> weights;   // out_size x stride
};
ResizeTaps resize_taps(int in_size, int out_size);

// --- preprocess.cpp
// (x - 127.5) / 127.5 in float32 for every byte: rescale 1/255 and normalise with mean = std = 0.5, fused the way
// torchvision does it.
const float* normalize_table();
// Patch rows of `frames` resized RGB frames of w x h (w, h multiples of 32); frame count even (pad before calling).
// rows = frames/2 * (h/16) * (w/16).
void write_patches(std::span<const uint8_t* const> frames, int w, int h, float* out);

// --- decode.cpp
// EXIF orientation (1..8, 1 = upright) of a JPEG (APP1) or PNG (eXIf); 1 if there is none.
int exif_orientation(std::span<const uint8_t> bytes);
// Applies an EXIF orientation as PIL's ImageOps.exif_transpose does.
Image apply_orientation(Image image, int orientation);
// RGBA -> RGB on white: round((c*a + 255*(255-a)) / 255), qwen-vl-utils' paste with the alpha as mask.
void composite_on_white(const uint8_t* rgba, size_t pixels, uint8_t* rgb);

// --- process.cpp: one child process with its standard output read through a pipe while it runs.
struct ProgramResult {
    int exit_code = -1;
    bool timed_out = false;
    bool stopped = false;       // the output callback asked to stop; the program was ended
    std::string errors;         // the last few KB of its standard error
};
// Called with each chunk of standard output; return false to stop the program.
using OutputSink = std::function<bool(std::span<const uint8_t>)>;
// exe: full path. Runs without a window, in a job that ends it if this process dies, with stdin closed.
Result<ProgramResult> run_program(const std::wstring& exe, const std::vector<std::wstring>& args,
                                  const OutputSink& on_output, uint32_t timeout_ms);
// Full paths of ffmpeg.exe / ffprobe.exe on PATH, or "" (looked up once).
const std::wstring& ffmpeg_exe();
const std::wstring& ffprobe_exe();
std::wstring widen(std::string_view utf8);
std::string narrow(std::wstring_view wide);

// A file in %TEMP% holding `bytes`, deleted when this object goes.
class TempFile {
public:
    TempFile() = default;
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    ~TempFile();
    Result<void> write(std::span<const uint8_t> bytes);
    const std::wstring& path() const { return path_; }

private:
    std::wstring path_;
};

// Reads "P6"/"P7" frames (PPM rgb24 or PAM rgba from ffmpeg's image2pipe) out of a byte stream as it arrives.
class NetpbmReader {
public:
    // Called with each whole frame: width, height, channels (3 or 4), pixels. Return an error to stop.
    using FrameSink = std::function<Result<void>(int w, int h, int channels, std::span<const uint8_t> pixels)>;
    NetpbmReader(FrameSink sink, int64_t max_pixels) : sink_(std::move(sink)), max_pixels_(max_pixels) {}
    // false once an error happened (error() says which); the caller then stops the program.
    bool feed(std::span<const uint8_t> bytes);
    bool mid_frame() const { return !header_.empty() || need_ > 0; }
    const std::string& error() const { return error_; }
    int frames() const { return frames_; }

private:
    bool parse_header();
    FrameSink sink_;
    int64_t max_pixels_;
    std::string header_;
    std::vector<uint8_t> pixels_;
    size_t need_ = 0;     // bytes of the frame in progress (0: reading a header)
    size_t filled_ = 0;
    int w_ = 0, h_ = 0, channels_ = 0;
    int frames_ = 0;
    std::string error_;
};

}  // namespace fp4::media::detail
