// decode.cpp - bytes of a picture become upright, opaque RGB8: stb_image for JPEG, PNG, BMP and GIF; ffmpeg.exe as a
// child process (rgba PAM through a pipe) for every other format. The size is read from the header and checked
// before any pixel is decoded. EXIF orientation as PIL's exif_transpose; transparency composited onto white.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "src/media/internal.h"
#include "src/media/stb.h"

namespace fp4::media {

namespace detail {

namespace {

struct Reader {
    std::span<const uint8_t> d;
    bool le = false;
    bool ok(size_t at, size_t n) const { return at <= d.size() && n <= d.size() - at; }
    uint32_t u16(size_t at) const {
        return le ? uint32_t(d[at]) | uint32_t(d[at + 1]) << 8 : uint32_t(d[at]) << 8 | uint32_t(d[at + 1]);
    }
    uint32_t u32(size_t at) const {
        return le ? uint32_t(d[at]) | uint32_t(d[at + 1]) << 8 | uint32_t(d[at + 2]) << 16 | uint32_t(d[at + 3]) << 24
                  : uint32_t(d[at]) << 24 | uint32_t(d[at + 1]) << 16 | uint32_t(d[at + 2]) << 8 | uint32_t(d[at + 3]);
    }
};

// Tag 0x0112 of IFD0 of a TIFF block (the EXIF payload).
int tiff_orientation(std::span<const uint8_t> tiff) {
    if (tiff.size() >= 6 && std::memcmp(tiff.data(), "Exif\0\0", 6) == 0) tiff = tiff.subspan(6);
    Reader r{tiff};
    if (!r.ok(0, 8)) return 1;
    if (tiff[0] == 'I' && tiff[1] == 'I') r.le = true;
    else if (!(tiff[0] == 'M' && tiff[1] == 'M')) return 1;
    if (r.u16(2) != 42) return 1;
    const size_t ifd = r.u32(4);
    if (!r.ok(ifd, 2)) return 1;
    const uint32_t n = r.u16(ifd);
    for (uint32_t k = 0; k < n; ++k) {
        const size_t e = ifd + 2 + size_t(k) * 12;
        if (!r.ok(e, 12)) return 1;
        if (r.u16(e) != 0x0112) continue;
        const uint32_t type = r.u16(e + 2);
        const uint32_t v = type == 3 ? r.u16(e + 8) : type == 4 ? r.u32(e + 8) : 1;
        return v >= 1 && v <= 8 ? int(v) : 1;
    }
    return 1;
}

uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }

}  // namespace

int exif_orientation(std::span<const uint8_t> b) {
    if (b.size() >= 4 && b[0] == 0xFF && b[1] == 0xD8) {   // JPEG: the first APP1 "Exif" segment
        size_t pos = 2;
        while (pos + 4 <= b.size()) {
            if (b[pos] != 0xFF) return 1;
            const uint8_t marker = b[pos + 1];
            if (marker == 0xFF) {   // fill byte
                ++pos;
                continue;
            }
            if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
                pos += 2;
                continue;
            }
            if (marker == 0xDA || marker == 0xD9) return 1;   // image data: no EXIF before it
            const size_t len = size_t(b[pos + 2]) << 8 | b[pos + 3];
            if (len < 2 || pos + 2 + len > b.size()) return 1;
            if (marker == 0xE1 && len >= 8 && std::memcmp(&b[pos + 4], "Exif\0\0", 6) == 0)
                return tiff_orientation(b.subspan(pos + 4, len - 2));
            pos += 2 + len;
        }
        return 1;
    }
    static constexpr uint8_t kPng[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (b.size() >= 8 && std::memcmp(b.data(), kPng, 8) == 0) {   // PNG: an eXIf chunk
        size_t pos = 8;
        while (pos + 12 <= b.size()) {
            const size_t len = be32(&b[pos]);
            if (len > b.size() - pos - 12) return 1;
            if (std::memcmp(&b[pos + 4], "eXIf", 4) == 0) return tiff_orientation(b.subspan(pos + 8, len));
            if (std::memcmp(&b[pos + 4], "IEND", 4) == 0) return 1;
            pos += 12 + len;
        }
    }
    return 1;
}

Image apply_orientation(Image in, int o) {
    if (o <= 1 || o > 8) return in;
    const int w = in.width, h = in.height;
    const bool swap = o >= 5;
    Image out;
    out.width = swap ? h : w;
    out.height = swap ? w : h;
    out.rgb.resize(in.rgb.size());
    for (int y = 0; y < out.height; ++y) {
        for (int x = 0; x < out.width; ++x) {
            int sx = x, sy = y;   // source pixel of output (x, y)
            switch (o) {
                case 2: sx = w - 1 - x; break;                    // mirror
                case 3: sx = w - 1 - x; sy = h - 1 - y; break;    // rotate 180
                case 4: sy = h - 1 - y; break;                    // flip
                case 5: sx = y; sy = x; break;                    // transpose
                case 6: sx = y; sy = h - 1 - x; break;            // rotate 90 clockwise
                case 7: sx = w - 1 - y; sy = h - 1 - x; break;    // transverse
                case 8: sx = w - 1 - y; sy = x; break;            // rotate 90 counter-clockwise
                default: break;
            }
            const uint8_t* s = &in.rgb[(size_t(sy) * w + sx) * 3];
            uint8_t* d = &out.rgb[(size_t(y) * out.width + x) * 3];
            d[0] = s[0];
            d[1] = s[1];
            d[2] = s[2];
        }
    }
    return out;
}

void composite_on_white(const uint8_t* rgba, size_t pixels, uint8_t* rgb) {
    for (size_t i = 0; i < pixels; ++i, rgba += 4, rgb += 3) {
        const uint32_t a = rgba[3];
        if (a == 255) {
            rgb[0] = rgba[0];
            rgb[1] = rgba[1];
            rgb[2] = rgba[2];
            continue;
        }
        for (int c = 0; c < 3; ++c) {
            const uint32_t t = uint32_t(rgba[c]) * a + 255 * (255 - a) + 128;
            rgb[c] = uint8_t(((t >> 8) + t) >> 8);
        }
    }
}

}  // namespace detail

namespace {

Result<void> check_size(int64_t w, int64_t h, const DecodeLimits& limits) {
    if (w <= 0 || h <= 0) return fail("picture of {}x{} pixels", w, h);
    if (w > limits.max_side || h > limits.max_side)
        return fail("picture of {}x{} pixels: a side above the limit of {}", w, h, limits.max_side);
    if (w * h > limits.max_pixels)
        return fail("picture of {}x{} pixels: above the limit of {} pixels", w, h, limits.max_pixels);
    return {};
}

std::string last_line(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    const size_t nl = s.find_last_of('\n');
    return nl == std::string::npos ? s : s.substr(nl + 1);
}

Result<Image> decode_with_ffmpeg(std::span<const uint8_t> bytes, const DecodeLimits& limits) {
    if (detail::ffmpeg_exe().empty()) return fail("not a JPEG, PNG, BMP or GIF, and ffmpeg is not on PATH");
    detail::TempFile file;
    if (auto w = file.write(bytes); !w) return std::unexpected(w.error());
    Image img;
    Result<void> size_error;
    detail::NetpbmReader reader(
        [&](int w, int h, int channels, std::span<const uint8_t> px) -> Result<void> {
            if (!img.rgb.empty()) return {};   // the first frame only
            if (auto c = check_size(w, h, limits); !c) {
                size_error = c;
                return c;
            }
            img.width = w;
            img.height = h;
            img.rgb.resize(size_t(w) * h * 3);
            if (channels == 4) detail::composite_on_white(px.data(), size_t(w) * h, img.rgb.data());
            else std::memcpy(img.rgb.data(), px.data(), img.rgb.size());
            return {};
        },
        limits.max_pixels);
    const std::vector<std::wstring> args = {
        L"-hide_banner", L"-nostdin", L"-v", L"error", L"-hwaccel", L"none", L"-protocol_whitelist", L"file",
        L"-max_pixels", std::to_wstring(limits.max_pixels), L"-i", L"file:" + file.path(), L"-map", L"0:v:0",
        L"-frames:v", L"1", L"-f", L"image2pipe", L"-c:v", L"pam", L"-pix_fmt", L"rgba", L"pipe:1"};
    auto run = detail::run_program(detail::ffmpeg_exe(), args,
                                   [&](std::span<const uint8_t> chunk) { return reader.feed(chunk); },
                                   limits.timeout_ms);
    if (!run) return std::unexpected(run.error());
    if (!size_error) return std::unexpected(size_error.error());
    if (!reader.error().empty()) return fail("ffmpeg output: {}", reader.error());
    if (run->timed_out) return fail("ffmpeg took more than {} ms on the picture", limits.timeout_ms);
    if (img.rgb.empty()) {
        const std::string why = last_line(run->errors);
        return fail("ffmpeg could not decode the picture{}{}", why.empty() ? "" : ": ", why);
    }
    return img;
}

}  // namespace

Result<Image> decode_image(std::span<const uint8_t> bytes, const DecodeLimits& limits) {
    if (bytes.empty()) return fail("empty picture");
    if (bytes.size() > size_t(INT32_MAX)) return fail("picture of {} bytes is too large", bytes.size());
    int w = 0, h = 0, comp = 0;
    const auto* data = reinterpret_cast<const stbi_uc*>(bytes.data());
    const int len = int(bytes.size());
    if (!stbi_info_from_memory(data, len, &w, &h, &comp)) {
        if (!limits.allow_ffmpeg) return fail("not a JPEG, PNG, BMP or GIF picture");
        return decode_with_ffmpeg(bytes, limits);
    }
    if (auto c = check_size(w, h, limits); !c) return std::unexpected(c.error());
    int got_w = 0, got_h = 0, got_comp = 0;
    stbi_uc* rgba = stbi_load_from_memory(data, len, &got_w, &got_h, &got_comp, 4);
    if (!rgba) {
        // A variant stb_image does not read (arithmetic-coded JPEG, say): ffmpeg may.
        const char* why = stbi_failure_reason();
        if (limits.allow_ffmpeg && !detail::ffmpeg_exe().empty()) {
            auto r = decode_with_ffmpeg(bytes, limits);
            if (r) return r;
        }
        return fail("the picture could not be decoded: {}", why ? why : "unknown error");
    }
    Image img;
    img.width = got_w;
    img.height = got_h;
    img.rgb.resize(size_t(got_w) * got_h * 3);
    detail::composite_on_white(rgba, size_t(got_w) * got_h, img.rgb.data());
    stbi_image_free(rgba);
    return detail::apply_orientation(std::move(img), detail::exif_orientation(bytes));
}

Result<ImageSize> probe_image(std::span<const uint8_t> bytes, const DecodeLimits& limits) {
    if (bytes.empty()) return fail("empty picture");
    int w = 0, h = 0, comp = 0;
    if (bytes.size() <= size_t(INT32_MAX) &&
        stbi_info_from_memory(reinterpret_cast<const stbi_uc*>(bytes.data()), int(bytes.size()), &w, &h, &comp)) {
        if (auto c = check_size(w, h, limits); !c) return std::unexpected(c.error());
        if (detail::exif_orientation(bytes) >= 5) std::swap(w, h);
        return ImageSize{w, h};
    }
    if (!limits.allow_ffmpeg) return fail("not a JPEG, PNG, BMP or GIF picture");
    if (detail::ffprobe_exe().empty()) return fail("not a JPEG, PNG, BMP or GIF, and ffprobe is not on PATH");
    detail::TempFile file;
    if (auto wr = file.write(bytes); !wr) return std::unexpected(wr.error());
    std::string text;
    const std::vector<std::wstring> args = {
        L"-hide_banner", L"-v", L"error", L"-protocol_whitelist", L"file", L"-select_streams", L"v:0",
        L"-show_entries", L"stream=width,height:stream_side_data=rotation", L"-of", L"default=noprint_wrappers=1",
        L"-i", L"file:" + file.path()};
    auto run = detail::run_program(detail::ffprobe_exe(), args, [&](std::span<const uint8_t> c) {
        text.append(reinterpret_cast<const char*>(c.data()), c.size());
        return text.size() < (1 << 20);
    }, limits.timeout_ms);
    if (!run) return std::unexpected(run.error());
    int rotation = 0;
    for (size_t pos = 0; pos < text.size();) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string_view line(text.data() + pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        const size_t eq = line.find('=');
        if (eq != std::string_view::npos) {
            const std::string_view key = line.substr(0, eq), value = line.substr(eq + 1);
            const int v = int(std::lround(std::atof(std::string(value).c_str())));   // rotation may be "-90.000000"
            if (key == "width") w = v;
            else if (key == "height") h = v;
            else if (key.ends_with("rotation")) rotation = v;
        }
        pos = nl + 1;
    }
    if (w <= 0 || h <= 0) {
        const std::string why = last_line(run->errors);
        return fail("ffprobe found no picture{}{}", why.empty() ? "" : ": ", why);
    }
    if (auto c = check_size(w, h, limits); !c) return std::unexpected(c.error());
    if (rotation % 180 != 0) std::swap(w, h);
    return ImageSize{w, h};
}

}  // namespace fp4::media
