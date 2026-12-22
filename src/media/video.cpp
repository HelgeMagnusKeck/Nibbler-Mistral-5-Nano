// video.cpp - ffprobe counts and times frames; ffmpeg samples and resizes them once. Qwen pairs those frames for its
// temporal tower, while Mistral preprocesses each as a still image with its own timestamp. Decoded frames arrive as
// PPM through a pipe, so a long video never sits in memory decoded.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>

#include "src/media/internal.h"

#pragma fp_contract(off)

namespace fp4::media {

// ------------------------------------------------------------------------------------------------ rules

Result<ImageSize> smart_resize_video(int frames, int height, int width, int64_t min_pixels, int64_t max_pixels) {
    if (frames < kTemporalPatch) return fail("a video needs at least {} frames, got {}", kTemporalPatch, frames);
    if (height <= 0 || width <= 0) return fail("video of {}x{} pixels", width, height);
    const int f = kFactor;
    int64_t h = height, w = width;
    if (h < f || w < f) {   // tiny frames: scale up so that the short side reaches 32
        const double s = std::max(double(f) / double(h), double(f) / double(w));
        h = int64_t(double(h) * s);
        w = int64_t(double(w) * s);
    }
    if (double(std::max(h, w)) / double(std::min(h, w)) > 200)
        return fail("aspect ratio of {}x{} is above 200", width, height);
    int64_t hb = int64_t(std::nearbyint(double(h) / f)) * f;
    int64_t wb = int64_t(std::nearbyint(double(w) / f)) * f;
    const int64_t tb = (int64_t(frames) + kTemporalPatch - 1) / kTemporalPatch * kTemporalPatch;
    if (tb * hb * wb > max_pixels) {
        const double beta = std::sqrt(double(tb * h * w) / double(max_pixels));
        hb = std::max<int64_t>(f, int64_t(std::floor(double(h) / beta / f)) * f);
        wb = std::max<int64_t>(f, int64_t(std::floor(double(w) / beta / f)) * f);
    } else if (tb * hb * wb < min_pixels) {
        const double beta = std::sqrt(double(min_pixels) / double(tb * h * w));
        hb = int64_t(std::ceil(double(h) * beta / f)) * f;
        wb = int64_t(std::ceil(double(w) * beta / f)) * f;
    }
    if (hb < f || wb < f) return fail("video of {}x{} rounds to nothing", width, height);
    if (hb > 1'000'000 || wb > 1'000'000) return fail("video of {}x{} resizes to {}x{}", width, height, wb, hb);
    return ImageSize{int(wb), int(hb)};
}

int64_t video_pixel_budget(int frames, const VideoOptions& o) {
    if (!o.cap_pixels_per_frame || frames <= 0) return o.max_pixels;
    const int64_t cap = int64_t(o.max_video_tokens) * kFactor * kFactor;
    const int64_t per_frame =
        std::max(std::min(cap, o.max_pixels / frames), static_cast<int64_t>(double(o.min_pixels) * 1.05));
    return per_frame * frames;
}

std::vector<int64_t> sample_frame_indices(int64_t total, double video_fps, const VideoOptions& o) {
    if (total <= 0) return {};
    if (!(video_fps > 0) || !std::isfinite(video_fps)) video_fps = 24;   // transformers' default without metadata
    const double n_real = double(total) / video_fps * o.fps;
    int64_t n = n_real >= 9.0e18 ? INT64_MAX : static_cast<int64_t>(n_real);
    n = std::min({std::max<int64_t>(n, o.min_frames), int64_t(o.max_frames), total});
    if (n <= 0) return {};
    // numpy.linspace(0, total - 1, n).round(): i * step, the last one exactly total - 1, halves to even
    std::vector<int64_t> idx(size_t(n), 0);
    if (n > 1) {
        const double step = double(total - 1) / double(n - 1);
        for (int64_t i = 0; i < n; ++i) idx[size_t(i)] = int64_t(std::nearbyint(double(i) * step + 0.0));
        idx.back() = total - 1;
    }
    return idx;
}

std::vector<double> frame_timestamps(std::span<const int64_t> indices, double video_fps) {
    if (indices.empty()) return {};
    if (!(video_fps > 0) || !std::isfinite(video_fps)) video_fps = 24;
    std::vector<int64_t> idx(indices.begin(), indices.end());
    while (idx.size() % kTemporalPatch) idx.push_back(idx.back());
    std::vector<double> out;
    out.reserve(idx.size() / kTemporalPatch);
    for (size_t i = 0; i < idx.size(); i += kTemporalPatch) {
        const double a = double(idx[i]) / video_fps, b = double(idx[i + kTemporalPatch - 1]) / video_fps;
        out.push_back((a + b) / 2);
    }
    return out;
}

double frame_timestamp(const VideoInfo& info, int64_t index) {
    if (index >= 0 && static_cast<uint64_t>(index) < info.frame_times.size())
        return info.frame_times[static_cast<size_t>(index)];
    const double fps = info.fps > 0 && std::isfinite(info.fps) ? info.fps : 24.0;
    return double(index) / fps;
}

std::string timestamp_text(double seconds) { return std::format("<{:.1f} seconds>", seconds); }

Result<VideoPlan> plan_video(const VideoInfo& info, const VideoOptions& o) {
    VideoPlan plan;
    plan.frame_indices = sample_frame_indices(info.frames, info.fps, o);
    const int n = int(plan.frame_indices.size());
    auto size = smart_resize_video(n, info.height, info.width, o.min_pixels, video_pixel_budget(n, o));
    if (!size) return std::unexpected(size.error());
    plan.width = size->width;
    plan.height = size->height;
    plan.grid = Grid{(n + kTemporalPatch - 1) / kTemporalPatch, size->height / kPatch, size->width / kPatch};
    std::vector<int64_t> padded(plan.frame_indices.begin(), plan.frame_indices.end());
    if (!padded.empty()) {
        while (padded.size() % kTemporalPatch) padded.push_back(padded.back());
        plan.timestamps.reserve(padded.size() / kTemporalPatch);
        for (size_t i = 0; i < padded.size(); i += kTemporalPatch) {
            const double a = frame_timestamp(info, padded[i]);
            const double b = frame_timestamp(info, padded[i + kTemporalPatch - 1]);
            plan.timestamps.push_back((a + b) / 2);
        }
    }
    return plan;
}

// ------------------------------------------------------------------------------------------------ ffprobe / ffmpeg

bool ffmpeg_available() { return !detail::ffmpeg_exe().empty() && !detail::ffprobe_exe().empty(); }

namespace {

bool parse_i64(std::string_view s, int64_t& v) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc() && r.ptr == s.data() + s.size();
}

bool parse_ratio(std::string_view s, double& v, int64_t* numerator = nullptr, int64_t* denominator = nullptr) {
    const size_t slash = s.find('/');
    int64_t num = 0, den = 1;
    if (slash == std::string_view::npos) {
        if (!parse_i64(s, num)) return false;
        v = double(num);
    } else {
        if (!parse_i64(s.substr(0, slash), num) || !parse_i64(s.substr(slash + 1), den) || den == 0 || num == 0)
            return false;
        v = double(num) / double(den);
    }
    if (numerator) *numerator = num;
    if (denominator) *denominator = den;
    return true;
}

std::string last_line(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    const size_t nl = s.find_last_of('\n');
    return nl == std::string::npos ? s : s.substr(nl + 1);
}

// ffprobe and ffmpeg read the path as a local file only: "file:" in front, and no other protocol allowed (an
// m3u8 or concat list cannot make them fetch URLs).
std::wstring input_arg(std::string_view path) { return L"file:" + detail::widen(path); }

}  // namespace

Result<VideoInfo> probe_video(std::string_view path, uint32_t timeout_ms) {
    if (detail::ffprobe_exe().empty()) return fail("ffprobe is not on PATH");
    std::string text;
    const std::vector<std::wstring> args = {
        L"-hide_banner", L"-v", L"error", L"-protocol_whitelist", L"file", L"-select_streams", L"v:0",
        L"-show_packets", L"-show_frames", L"-show_entries",
        L"stream=width,height,time_base,avg_frame_rate,duration:stream_side_data=rotation:packet=pts,duration,flags:"
        L"frame=best_effort_timestamp",
        L"-of", L"compact", L"-i", input_arg(path)};
    auto run = detail::run_program(detail::ffprobe_exe(), args, [&](std::span<const uint8_t> c) {
        text.append(reinterpret_cast<const char*>(c.data()), c.size());
        return text.size() < (size_t(256) << 20);
    }, timeout_ms);
    if (!run) return std::unexpected(run.error());
    if (run->timed_out) return fail("ffprobe took more than {} ms", timeout_ms);

    VideoInfo info;
    int64_t packets = 0, min_pts = INT64_MAX, max_end = INT64_MIN;
    std::vector<int64_t> packet_pts;
    std::vector<int64_t> frame_pts;
    double time_base = 0, header_fps = 0, header_duration = 0;
    int64_t time_base_num = 0, time_base_den = 1;
    for (size_t pos = 0; pos < text.size();) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string_view line(text.data() + pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        const bool is_packet = line.starts_with("packet|"), is_frame = line.starts_with("frame|");
        const bool is_stream = line.starts_with("stream|");
        if (!is_packet && !is_frame && !is_stream) continue;
        int64_t pts = INT64_MIN, dur = 0;
        bool discard = false;
        for (size_t f = line.find('|'); f != std::string_view::npos;) {
            const size_t next = line.find('|', f + 1);
            const std::string_view kv = line.substr(f + 1, next == std::string_view::npos ? std::string_view::npos
                                                                                           : next - f - 1);
            f = next;
            const size_t eq = kv.find('=');
            if (eq == std::string_view::npos) continue;
            const std::string_view k = kv.substr(0, eq), v = kv.substr(eq + 1);
            int64_t iv = 0;
            if (is_packet) {
                if (k == "pts" && parse_i64(v, iv)) pts = iv;
                else if (k == "duration" && parse_i64(v, iv)) dur = iv;
                else if (k == "flags") discard = v.find('D') != std::string_view::npos;
            } else if (is_frame && k == "best_effort_timestamp" && parse_i64(v, iv)) {
                pts = iv;
            } else if (k == "width" && parse_i64(v, iv)) {
                info.width = int(iv);
            } else if (k == "height" && parse_i64(v, iv)) {
                info.height = int(iv);
            } else if (k == "time_base") {
                parse_ratio(v, time_base, &time_base_num, &time_base_den);
            } else if (k == "avg_frame_rate") {
                parse_ratio(v, header_fps);
            } else if (k == "duration") {
                double d = 0;
                const auto r = std::from_chars(v.data(), v.data() + v.size(), d);
                if (r.ec == std::errc()) header_duration = d;
            } else if (k.ends_with("rotation")) {   // "90" or "-90.000000", depending on the ffprobe version
                double d = 0;
                const auto r = std::from_chars(v.data(), v.data() + v.size(), d);
                if (r.ec == std::errc()) info.rotation = int(std::lround(d));
            }
        }
        // Packets an edit list discards never come out of the decoder: not counted, so that frame n of the count
        // is frame n of what ffmpeg delivers.
        if (is_packet && !discard) {
            ++packets;
            if (pts != INT64_MIN) {
                min_pts = std::min(min_pts, pts);
                max_end = std::max(max_end, pts + dur);
            }
            packet_pts.push_back(pts);
        } else if (is_frame) {
            frame_pts.push_back(pts);
        }
    }
    if (packets == 0 || info.width <= 0 || info.height <= 0) {
        const std::string why = last_line(run->errors);
        return fail("no video stream found{}{}", why.empty() ? "" : ": ", why);
    }
    info.frames = packets;
    // torchcodec: average_fps = frames / (end - begin) from the scan, the header's rate if the scan has no times
    if (time_base > 0 && min_pts != INT64_MAX && max_end > min_pts) {
        const double begin = double(min_pts) * time_base, end = double(max_end) * time_base;
        info.duration = end - begin;
        info.fps = double(packets) / info.duration;
    } else {
        info.fps = header_fps > 0 ? header_fps : 24.0;
        info.duration = header_duration > 0 ? header_duration : double(packets) / info.fps;
    }
    const std::vector<int64_t>& times = frame_pts.empty() ? packet_pts : frame_pts;
    info.frame_times.resize(times.size());
    for (size_t i = 0; i < times.size(); ++i) {
        if (time_base_num > 0 && time_base_den > 0 && times[i] != INT64_MIN && min_pts != INT64_MAX)
            info.frame_times[i] =
                ((double(times[i]) - double(min_pts)) * double(time_base_num)) / double(time_base_den);
        else
            info.frame_times[i] = double(i) / info.fps;
    }
    if (info.rotation % 180 != 0) std::swap(info.width, info.height);
    return info;
}

Result<VideoFrames> decode_video_frames(std::string_view path, const VideoOptions& o) {
    if (detail::ffmpeg_exe().empty()) return fail("ffmpeg is not on PATH");
    auto info = probe_video(path, std::min<uint32_t>(o.timeout_ms, 60'000));
    if (!info) return std::unexpected(info.error());
    if (int64_t(info->width) * info->height > o.max_input_pixels)
        return fail("video frames of {}x{} pixels: above the limit of {}", info->width, info->height,
                    o.max_input_pixels);
    auto plan = plan_video(*info, o);
    if (!plan) return std::unexpected(plan.error());

    VideoFrames out;
    out.info = *info;
    out.plan = std::move(*plan);
    const size_t n = out.plan.frame_indices.size();

    // select= passes the sampled frames (n counts decoded frames from 0, the index torchcodec uses).
    std::wstring select = L"select='";
    for (size_t i = 0; i < n; ++i) {
        if (i) select += L'+';
        select += L"eq(n\\," + std::to_wstring(out.plan.frame_indices[i]) + L")";
    }
    select += L"'";

    std::vector<uint8_t> frames;   // n resized frames, RGB interleaved
    size_t frame_bytes = 0;
    size_t got = 0;
    detail::NetpbmReader reader(
        [&](int w, int h, int, std::span<const uint8_t> px) -> Result<void> {
            if (got >= n) return {};
            if (got == 0) {
                if (w != out.info.width || h != out.info.height) {
                    // the decoder disagrees with the header (rotation, cropping): plan for what really comes
                    out.info.width = w;
                    out.info.height = h;
                    auto p = plan_video(out.info, o);
                    if (!p) return std::unexpected(p.error());
                    out.plan = std::move(*p);
                }
                frame_bytes = size_t(out.plan.width) * out.plan.height * 3;
                frames.resize(frame_bytes * n);
            } else if (w != out.info.width || h != out.info.height) {
                return fail("frame {} is {}x{}, the first was {}x{}", got, w, h, out.info.width, out.info.height);
            }
            detail::resize_rgb(px.data(), w, h, frames.data() + got * frame_bytes, out.plan.width, out.plan.height);
            ++got;
            return {};
        },
        o.max_input_pixels);
    const std::vector<std::wstring> args = {
        L"-hide_banner", L"-nostdin", L"-v", L"error", L"-hwaccel", L"none", L"-protocol_whitelist", L"file",
        L"-max_pixels", std::to_wstring(o.max_input_pixels), L"-i", input_arg(path), L"-map", L"0:v:0", L"-vf",
        select, L"-fps_mode", L"passthrough", L"-f", L"image2pipe", L"-c:v", L"ppm", L"-pix_fmt", L"rgb24",
        L"pipe:1"};
    auto run = detail::run_program(detail::ffmpeg_exe(), args,
                                   [&](std::span<const uint8_t> chunk) { return reader.feed(chunk); }, o.timeout_ms);
    if (!run) return std::unexpected(run.error());
    if (!reader.error().empty()) return fail("decoding the video: {}", reader.error());
    if (run->timed_out) return fail("ffmpeg took more than {} ms on the video", o.timeout_ms);
    if (got == 0) {
        const std::string why = last_line(run->errors);
        return fail("ffmpeg delivered no frame{}{}", why.empty() ? "" : ": ", why);
    }
    // Frames the decoder did not deliver (a broken tail, a count that disagrees): the last one stands in.
    out.missing_frames = int(n - got);
    for (size_t k = got; k < n; ++k)
        std::memcpy(frames.data() + k * frame_bytes, frames.data() + (got - 1) * frame_bytes, frame_bytes);
    out.rgb = std::move(frames);
    return out;
}

Result<VideoFrames> decode_video_frames_bytes(std::span<const uint8_t> bytes, const VideoOptions& o) {
    if (bytes.empty()) return fail("empty video");
    detail::TempFile file;
    if (auto w = file.write(bytes); !w) return std::unexpected(w.error());
    return decode_video_frames(detail::narrow(file.path()), o);
}

Result<VideoPatches> preprocess_video(std::string_view path, const VideoOptions& o) {
    auto frames = decode_video_frames(path, o);
    if (!frames) return std::unexpected(frames.error());
    VideoPatches out;
    out.info = frames->info;
    out.plan = std::move(frames->plan);
    out.missing_frames = frames->missing_frames;
    const size_t n = out.plan.frame_indices.size();
    const size_t frame_bytes = size_t(out.plan.width) * out.plan.height * 3;

    std::vector<const uint8_t*> ptrs;
    for (size_t k = 0; k < n; ++k) ptrs.push_back(frames->rgb.data() + k * frame_bytes);
    while (ptrs.size() % kTemporalPatch) ptrs.push_back(ptrs.back());   // an odd count repeats the last frame

    Patches& p = out.patches;
    p.grid = out.plan.grid;
    p.rows = out.plan.rows();
    p.width = out.plan.width;
    p.height = out.plan.height;
    p.values = std::make_unique_for_overwrite<float[]>(size_t(p.rows) * kRowValues);
    detail::write_patches(ptrs, p.width, p.height, p.values.get());
    return out;
}

Result<VideoPatches> preprocess_video_bytes(std::span<const uint8_t> bytes, const VideoOptions& o) {
    if (bytes.empty()) return fail("empty video");
    detail::TempFile file;
    if (auto w = file.write(bytes); !w) return std::unexpected(w.error());
    return preprocess_video(detail::narrow(file.path()), o);
}

Result<MistralVideoPlan> plan_mistral_video(std::string_view path, const VideoOptions& video_options,
                                            const MistralImageOptions& image_options) {
    auto info = probe_video(path, std::min<uint32_t>(video_options.timeout_ms, 60'000));
    if (!info) return std::unexpected(info.error());
    if (int64_t(info->width) * info->height > video_options.max_input_pixels)
        return fail("video frames of {}x{} pixels: above the limit of {}", info->width, info->height,
                    video_options.max_input_pixels);
    auto sampling = plan_video(*info, video_options);
    if (!sampling) return std::unexpected(sampling.error());
    auto image = plan_mistral_image(sampling->width, sampling->height, image_options);
    if (!image) return std::unexpected(image.error());

    MistralVideoPlan out;
    out.info = *info;
    out.sampling = std::move(*sampling);
    out.image = *image;
    for (int64_t index : out.sampling.frame_indices)
        out.timestamps.push_back(frame_timestamp(out.info, index));
    return out;
}

Result<MistralVideoPlan> plan_mistral_video_bytes(std::span<const uint8_t> bytes,
                                                  const VideoOptions& video_options,
                                                  const MistralImageOptions& image_options) {
    if (bytes.empty()) return fail("empty video");
    detail::TempFile file;
    if (auto w = file.write(bytes); !w) return std::unexpected(w.error());
    return plan_mistral_video(detail::narrow(file.path()), video_options, image_options);
}

Result<MistralVideoPatches> preprocess_mistral_video(std::string_view path, const VideoOptions& video_options,
                                                     const MistralImageOptions& image_options) {
    auto frames = decode_video_frames(path, video_options);
    if (!frames) return std::unexpected(frames.error());
    if (frames->plan.frame_indices.empty()) return fail("video has no sampled frames");
    auto image = plan_mistral_image(frames->plan.width, frames->plan.height, image_options);
    if (!image) return std::unexpected(image.error());

    MistralVideoPatches out;
    out.image = *image;
    out.frame_indices = frames->plan.frame_indices;
    out.info = frames->info;
    out.missing_frames = frames->missing_frames;
    for (int64_t index : out.frame_indices)
        out.timestamps.push_back(frame_timestamp(out.info, index));

    out.rows_per_frame = int64_t(out.image.grid.h) * out.image.grid.w;
    if (out.rows_per_frame <= 0 ||
        uint64_t(out.rows_per_frame) > std::numeric_limits<size_t>::max() / kMistralRowValues)
        return fail("invalid Mistral video frame grid");
    const size_t values_per_frame = size_t(out.rows_per_frame) * kMistralRowValues;
    if (out.frame_indices.size() > std::numeric_limits<size_t>::max() / values_per_frame)
        return fail("Mistral video patch array is too large");
    const size_t frame_bytes = size_t(frames->plan.width) * frames->plan.height * 3;
    out.values = std::make_unique_for_overwrite<float[]>(values_per_frame * out.frame_indices.size());

    Image frame;
    frame.width = frames->plan.width;
    frame.height = frames->plan.height;
    for (size_t i = 0; i < out.frame_indices.size(); ++i) {
        const uint8_t* begin = frames->rgb.data() + i * frame_bytes;
        frame.rgb.assign(begin, begin + frame_bytes);
        std::span<float> dst(out.values.get() + i * values_per_frame, values_per_frame);
        if (auto written = write_mistral_image_patches(frame, out.image, dst); !written)
            return std::unexpected(written.error());
    }
    return out;
}

Result<MistralVideoPatches> preprocess_mistral_video_bytes(std::span<const uint8_t> bytes,
                                                           const VideoOptions& video_options,
                                                           const MistralImageOptions& image_options) {
    if (bytes.empty()) return fail("empty video");
    detail::TempFile file;
    if (auto w = file.write(bytes); !w) return std::unexpected(w.error());
    return preprocess_mistral_video(detail::narrow(file.path()), video_options, image_options);
}

}  // namespace fp4::media
