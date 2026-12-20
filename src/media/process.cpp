// process.cpp - ffmpeg and ffprobe run as child processes (never linked): standard output read through a pipe while
// the program runs, standard error kept for the error message, a time limit, and a job object so that a child never
// outlives the server. Also the PATH lookup, temporary files and the reader of the PPM / PAM frames ffmpeg writes.
// The child process, the PATH lookup and the temporary files are Windows code; process_linux.cpp is their Linux side.
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <thread>

#include "src/media/internal.h"

namespace fp4::media::detail {

#ifdef _WIN32
std::wstring widen(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    std::wstring w(size_t(std::max(n, 0)), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
    return w;
}

std::string narrow(std::wstring_view w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(size_t(std::max(n, 0)), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

namespace {

// The PATH directories only (SearchPath would also look in the current directory).
std::wstring find_on_path(const wchar_t* name) {
    const DWORD n = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    if (n == 0) return {};
    std::wstring path(n, L'\0');
    path.resize(GetEnvironmentVariableW(L"PATH", path.data(), n));
    size_t pos = 0;
    while (pos <= path.size()) {
        size_t end = path.find(L';', pos);
        if (end == std::wstring::npos) end = path.size();
        std::wstring dir = path.substr(pos, end - pos);
        if (dir.size() >= 2 && dir.front() == L'"' && dir.back() == L'"') dir = dir.substr(1, dir.size() - 2);
        if (!dir.empty()) {
            if (dir.back() != L'\\' && dir.back() != L'/') dir += L'\\';
            const std::wstring full = dir + name;
            const DWORD attr = GetFileAttributesW(full.c_str());
            if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) return full;
        }
        pos = end + 1;
    }
    return {};
}

// One argument as CommandLineToArgvW reads it back.
void append_quoted(std::wstring& cmd, const std::wstring& arg) {
    if (!cmd.empty()) cmd += L' ';
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        cmd += arg;
        return;
    }
    cmd += L'"';
    size_t backslashes = 0;
    for (const wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        if (c == L'"') cmd.append(backslashes * 2 + 1, L'\\');
        else cmd.append(backslashes, L'\\');
        backslashes = 0;
        cmd += c;
    }
    cmd.append(backslashes * 2, L'\\');
    cmd += L'"';
}

struct Handle {
    HANDLE h = nullptr;
    Handle() = default;
    explicit Handle(HANDLE v) : h(v == INVALID_HANDLE_VALUE ? nullptr : v) {}
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { reset(); }
    void reset() {
        if (h) CloseHandle(h);
        h = nullptr;
    }
};

std::string win_error(DWORD code) {
    wchar_t* buf = nullptr;
    FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                   nullptr, code, 0, reinterpret_cast<wchar_t*>(&buf), 0, nullptr);
    std::string s = buf ? narrow(buf) : std::string("error ") + std::to_string(code);
    if (buf) LocalFree(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == '.')) s.pop_back();
    return s;
}

}  // namespace

const std::wstring& ffmpeg_exe() {
    static const std::wstring path = find_on_path(L"ffmpeg.exe");
    return path;
}

const std::wstring& ffprobe_exe() {
    static const std::wstring path = find_on_path(L"ffprobe.exe");
    return path;
}

Result<ProgramResult> run_program(const std::wstring& exe, const std::vector<std::wstring>& args,
                                  const OutputSink& on_output, uint32_t timeout_ms) {
    std::wstring cmd;
    append_quoted(cmd, exe);
    for (const auto& a : args) append_quoted(cmd, a);
    if (cmd.size() >= 32000) return fail("command line of {} characters is too long", cmd.size());

    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE out_r = nullptr, out_w = nullptr, err_r = nullptr, err_w = nullptr;
    if (!CreatePipe(&out_r, &out_w, &sa, 1 << 20)) return fail("CreatePipe: {}", win_error(GetLastError()));
    Handle out_read(out_r), out_write(out_w);
    if (!CreatePipe(&err_r, &err_w, &sa, 0)) return fail("CreatePipe: {}", win_error(GetLastError()));
    Handle err_read(err_r), err_write(err_w);
    SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0);
    Handle nul(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr));
    if (!nul.h) return fail("opening NUL: {}", win_error(GetLastError()));

    // Exactly these three handles go to the child, whatever else this process has open as inheritable.
    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    std::vector<uint8_t> attr_buf(attr_size);
    auto* attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
    if (!InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size))
        return fail("InitializeProcThreadAttributeList: {}", win_error(GetLastError()));
    HANDLE inherit[3] = {nul.h, out_w, err_w};
    if (!UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof inherit, nullptr,
                                   nullptr)) {
        DeleteProcThreadAttributeList(attrs);
        return fail("UpdateProcThreadAttribute: {}", win_error(GetLastError()));
    }
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = nul.h;
    si.StartupInfo.hStdOutput = out_w;
    si.StartupInfo.hStdError = err_w;
    si.lpAttributeList = attrs;

    Handle job(CreateJobObjectW(nullptr, nullptr));
    if (!job.h) {
        DeleteProcThreadAttributeList(attrs);
        return fail("CreateJobObject: {}", win_error(GetLastError()));
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job.h, JobObjectExtendedLimitInformation, &limits, sizeof limits);

    PROCESS_INFORMATION pi{};
    const BOOL created = CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE,
                                        CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                        nullptr, &si.StartupInfo, &pi);
    const DWORD create_error = GetLastError();
    DeleteProcThreadAttributeList(attrs);
    out_write.reset();   // the child holds its own copies; EOF comes when it exits
    err_write.reset();
    nul.reset();
    if (!created) return fail("starting {}: {}", narrow(exe), win_error(create_error));
    Handle process(pi.hProcess), thread(pi.hThread);
    AssignProcessToJobObject(job.h, pi.hProcess);
    ResumeThread(pi.hThread);

    ProgramResult result;
    std::atomic<bool> timed_out{false};
    Handle done(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    std::thread err_thread, watchdog;
    try {
        err_thread = std::thread([&] {
            char buf[4096];
            DWORD n = 0;
            while (ReadFile(err_r, buf, sizeof buf, &n, nullptr) && n > 0) {
                result.errors.append(buf, n);
                if (result.errors.size() > 16384) result.errors.erase(0, result.errors.size() - 8192);
            }
        });
        watchdog = std::thread([&] {
            HANDLE waits[2] = {pi.hProcess, done.h};
            if (WaitForMultipleObjects(2, waits, FALSE, timeout_ms) == WAIT_TIMEOUT) {
                timed_out = true;
                TerminateProcess(pi.hProcess, 1);
            }
        });
    } catch (...) {
        TerminateProcess(pi.hProcess, 1);
        if (err_thread.joinable()) err_thread.join();
        return fail("could not start a thread for {}", narrow(exe));
    }

    std::vector<uint8_t> buf(size_t(1) << 20);
    for (;;) {
        DWORD n = 0;
        if (!ReadFile(out_r, buf.data(), DWORD(buf.size()), &n, nullptr) || n == 0) break;
        if (!result.stopped && !on_output(std::span<const uint8_t>(buf.data(), n))) {
            result.stopped = true;
            TerminateProcess(pi.hProcess, 1);
        }
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    SetEvent(done.h);
    watchdog.join();
    err_thread.join();
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    result.exit_code = int(code);
    result.timed_out = timed_out;
    return result;
}

TempFile::~TempFile() {
    if (!path_.empty()) DeleteFileW(path_.c_str());
}

Result<void> TempFile::write(std::span<const uint8_t> bytes) {
    wchar_t dir[MAX_PATH + 1];
    const DWORD n = GetTempPathW(MAX_PATH + 1, dir);
    if (n == 0 || n > MAX_PATH) return fail("no temporary folder: {}", win_error(GetLastError()));
    wchar_t name[MAX_PATH + 1];
    if (!GetTempFileNameW(dir, L"nbm", 0, name)) return fail("GetTempFileName: {}", win_error(GetLastError()));
    path_ = name;   // created (empty) by GetTempFileName: delete it from now on
    Handle f(CreateFileW(name, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY, nullptr));
    if (!f.h) return fail("creating {}: {}", narrow(path_), win_error(GetLastError()));
    size_t done = 0;
    while (done < bytes.size()) {
        const DWORD chunk = DWORD(std::min<size_t>(bytes.size() - done, size_t(1) << 30));
        DWORD wrote = 0;
        if (!WriteFile(f.h, bytes.data() + done, chunk, &wrote, nullptr) || wrote == 0)
            return fail("writing {}: {}", narrow(path_), win_error(GetLastError()));
        done += wrote;
    }
    return {};
}
#endif   // _WIN32

// --- NetpbmReader: "P6\n<w> <h>\n255\n" + rgb24 (ffmpeg's ppm) or "P7\nWIDTH w\nHEIGHT h\nDEPTH 4\nMAXVAL 255\n
// TUPLTYPE RGB_ALPHA\nENDHDR\n" + rgba (pam), one after the other.

namespace {

bool is_space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

bool header_done(const std::string& h) {
    if (h.size() < 2) return false;
    if (h[1] == '7') return h.size() >= 7 && h.ends_with("ENDHDR\n");
    // P6: four tokens, the last one ended by exactly the newest character
    if (!is_space(h.back()) || is_space(h[h.size() - 2])) return false;
    int tokens = 0;
    for (size_t i = 0; i < h.size(); ++i)
        if (!is_space(h[i]) && (i + 1 == h.size() || is_space(h[i + 1]))) ++tokens;
    return tokens == 4;
}

int to_int(std::string_view s) {
    int v = -1;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    return r.ec == std::errc() && r.ptr == s.data() + s.size() ? v : -1;
}

}  // namespace

bool NetpbmReader::parse_header() {
    std::vector<std::string_view> tok;
    const std::string_view h = header_;
    for (size_t i = 0; i < h.size();) {
        while (i < h.size() && is_space(h[i])) ++i;
        size_t j = i;
        while (j < h.size() && !is_space(h[j])) ++j;
        if (j > i) tok.push_back(h.substr(i, j - i));
        i = j;
    }
    int maxval = -1;
    if (tok.size() == 4 && tok[0] == "P6") {
        w_ = to_int(tok[1]);
        h_ = to_int(tok[2]);
        maxval = to_int(tok[3]);
        channels_ = 3;
    } else if (!tok.empty() && tok[0] == "P7") {
        channels_ = -1;
        for (size_t i = 1; i + 1 < tok.size(); ++i) {
            if (tok[i] == "WIDTH") w_ = to_int(tok[i + 1]);
            else if (tok[i] == "HEIGHT") h_ = to_int(tok[i + 1]);
            else if (tok[i] == "DEPTH") channels_ = to_int(tok[i + 1]);
            else if (tok[i] == "MAXVAL") maxval = to_int(tok[i + 1]);
        }
    } else {
        error_ = "not a PPM/PAM frame header";
        return false;
    }
    if (w_ <= 0 || h_ <= 0 || maxval != 255 || (channels_ != 3 && channels_ != 4)) {
        error_ = "unexpected frame header '" + header_.substr(0, 64) + "'";
        return false;
    }
    if (int64_t(w_) * h_ > max_pixels_) {
        error_ = "frame of " + std::to_string(w_) + "x" + std::to_string(h_) + " pixels is above the limit";
        return false;
    }
    return true;
}

bool NetpbmReader::feed(std::span<const uint8_t> bytes) {
    if (!error_.empty()) return false;
    while (!bytes.empty()) {
        if (need_ == 0) {
            header_.push_back(char(bytes[0]));
            bytes = bytes.subspan(1);
            if (header_.size() > 256) {
                error_ = "frame header too long";
                return false;
            }
            if (header_done(header_)) {
                if (!parse_header()) return false;
                header_.clear();
                need_ = size_t(w_) * size_t(h_) * size_t(channels_);
                pixels_.resize(need_);
                filled_ = 0;
            }
            continue;
        }
        const size_t take = std::min(need_ - filled_, bytes.size());
        std::memcpy(pixels_.data() + filled_, bytes.data(), take);
        filled_ += take;
        bytes = bytes.subspan(take);
        if (filled_ == need_) {
            need_ = 0;
            ++frames_;
            if (auto r = sink_(w_, h_, channels_, std::span<const uint8_t>(pixels_.data(), pixels_.size())); !r) {
                error_ = r.error().message;
                return false;
            }
        }
    }
    return true;
}

}  // namespace fp4::media::detail
