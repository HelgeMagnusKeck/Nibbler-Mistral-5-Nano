// process_linux.cpp - the Linux side of process.cpp: ffmpeg and ffprobe run as child processes with the arguments as
// an argv array (no shell, nothing to quote), standard output and standard error read through pipes by one poll()
// loop that also holds the time limit, and a child that never outlives the server: it sits in a process group of its
// own that is killed when the limit hits or the caller stops it, and the kernel kills it when the server dies.
// Also the PATH lookup and the temporary files.
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <system_error>

#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "src/media/internal.h"
#include "src/sys/linux.h"

extern char** environ;

namespace fp4::media::detail {

// The shared code keeps paths and arguments as std::wstring (what CreateProcessW wants on Windows); here wchar_t
// holds one code point and the kernel wants bytes. A file name on Linux may hold bytes that are not UTF-8: each such
// byte becomes U+DC80..U+DCFF and comes back as the same byte, so narrow(widen(x)) == x for every x.
std::wstring widen(std::string_view s) {
    std::wstring w;
    w.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const uint32_t c = uint8_t(s[i]);
        if (c < 0x80) {
            w += wchar_t(c);
            ++i;
            continue;
        }
        const size_t more = c >= 0xF5 ? 0 : c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC2 ? 1 : 0;
        uint32_t v = more == 3 ? c & 0x07 : more == 2 ? c & 0x0F : c & 0x1F;
        bool good = more > 0 && more < s.size() - i;
        for (size_t k = 1; good && k <= more; ++k) {
            const uint32_t t = uint8_t(s[i + k]);
            good = (t & 0xC0) == 0x80;
            v = v << 6 | (t & 0x3F);
        }
        // the shortest form only, no surrogates, nothing above U+10FFFF: one spelling per code point
        static constexpr uint32_t kLowest[4] = {0, 0x80, 0x800, 0x10000};
        if (good && v >= kLowest[more] && v <= 0x10FFFF && !(v >= 0xD800 && v <= 0xDFFF)) {
            w += wchar_t(v);
            i += more + 1;
        } else {
            w += wchar_t(0xDC00 + c);
            ++i;
        }
    }
    return w;
}

std::string narrow(std::wstring_view w) {
    std::string s;
    s.reserve(w.size());
    for (const wchar_t wc : w) {
        const uint32_t v = uint32_t(wc);
        if (v < 0x80) {
            s += char(v);
        } else if (v >= 0xDC80 && v <= 0xDCFF) {   // a byte widen() could not read as UTF-8
            s += char(v - 0xDC00);
        } else if (v < 0x800) {
            s += char(0xC0 | v >> 6);
            s += char(0x80 | (v & 0x3F));
        } else if (v < 0x10000) {
            s += char(0xE0 | v >> 12);
            s += char(0x80 | (v >> 6 & 0x3F));
            s += char(0x80 | (v & 0x3F));
        } else {
            s += char(0xF0 | (v >> 18 & 0x07));
            s += char(0x80 | (v >> 12 & 0x3F));
            s += char(0x80 | (v >> 6 & 0x3F));
            s += char(0x80 | (v & 0x3F));
        }
    }
    return s;
}

namespace {

// The PATH directories only. An empty entry means the current directory to a shell; it is skipped, as the Windows
// side never looks there either.
std::wstring find_on_path(std::string_view name) {
    const char* env = std::getenv("PATH");
    if (!env) return {};
    const std::string_view path = env;
    for (size_t pos = 0; pos <= path.size();) {
        size_t end = path.find(':', pos);
        if (end == std::string_view::npos) end = path.size();
        std::string full(path.substr(pos, end - pos));
        pos = end + 1;
        if (full.empty()) continue;
        if (full.back() != '/') full += '/';
        full += name;
        struct stat st;
        if (stat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode) && access(full.c_str(), X_OK) == 0)
            return widen(full);
    }
    return {};
}

struct Fd {
    int fd = -1;
    Fd() = default;
    explicit Fd(int v) : fd(v) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { reset(); }
    void reset() {
        if (fd >= 0) close(fd);
        fd = -1;
    }
};

std::string os_error(int code) { return std::generic_category().message(code); }

// What the child needs between its birth and execve(), all of it made before the child exists.
struct Launch {
    const char* exe = nullptr;
    char* const* argv = nullptr;
    int fds[3] = {-1, -1, -1};          // become standard input, output and error
    pid_t server = 0;
    const sigset_t* signal_mask = nullptr;
    int error = 0;                      // errno of the step that failed; read by the parent (shared memory)
};

// Runs in the child, which shares the server's memory until execve() (CLONE_VM): only system calls here, no
// allocation, nothing that takes a lock, and it never returns into the server's code.
int launch_child(void* arg) {
    Launch& l = *static_cast<Launch*>(arg);
    // The server's signal handlers must not run in here; the new program starts with every signal at its default.
    struct sigaction standard {};
    standard.sa_handler = SIG_DFL;
    for (int sig = 1; sig < NSIG; ++sig) sigaction(sig, &standard, nullptr);   // refused for KILL and STOP: fine
    bool ok = setpgid(0, 0) == 0;   // a group of its own: what it starts can be killed with it
    // The kernel kills the child when the server (the thread that started it) dies, however it dies. If the server
    // died before this call, nobody would be told: look once.
    ok = ok && prctl(PR_SET_PDEATHSIG, SIGKILL) == 0;
    if (ok && getppid() != l.server) _exit(127);
    for (int k = 0; ok && k < 3; ++k)   // out of the way of the numbers 0..2 that are written next
        if (l.fds[k] < 3) ok = (l.fds[k] = fcntl(l.fds[k], F_DUPFD, 3)) >= 0;
    for (int k = 0; ok && k < 3; ++k) ok = dup2(l.fds[k], k) == k;
    if (ok) {
        // Exactly these three go to the new program, whatever else the server has open without O_CLOEXEC. A
        // kernel before 5.9 has no close_range(); then O_CLOEXEC on our own descriptors is all there is.
        close_range(3, ~0u, 0);
        sigprocmask(SIG_SETMASK, l.signal_mask, nullptr);
        execve(l.exe, l.argv, environ);
    }
    l.error = errno;
    _exit(127);
}

uint64_t ms_to_ns(uint64_t ms) { return ms * 1'000'000ull; }

}  // namespace

const std::wstring& ffmpeg_exe() {
    static const std::wstring path = find_on_path("ffmpeg");
    return path;
}

const std::wstring& ffprobe_exe() {
    static const std::wstring path = find_on_path("ffprobe");
    return path;
}

Result<ProgramResult> run_program(const std::wstring& exe, const std::vector<std::wstring>& args,
                                  const OutputSink& on_output, uint32_t timeout_ms) {
    const std::string exe8 = narrow(exe);
    std::vector<std::string> args8;
    args8.reserve(args.size());
    for (const auto& a : args) args8.push_back(narrow(a));
    std::vector<char*> argv;
    argv.reserve(args8.size() + 2);
    argv.push_back(const_cast<char*>(exe8.c_str()));
    for (auto& a : args8) argv.push_back(a.data());
    argv.push_back(nullptr);

    // O_CLOEXEC on everything: another thread may start a program at the same moment and must not hand it these.
    int out_pipe[2], err_pipe[2];
    if (pipe2(out_pipe, O_CLOEXEC) != 0) return fail("pipe: {}", os_error(errno));
    Fd out_read(out_pipe[0]), out_write(out_pipe[1]);
    if (pipe2(err_pipe, O_CLOEXEC) != 0) return fail("pipe: {}", os_error(errno));
    Fd err_read(err_pipe[0]), err_write(err_pipe[1]);
    // 1 MiB instead of 64 KiB, as on Windows: a 1920x1080 frame is 6 MB, and the writer sleeps each time the pipe
    // is full. Refused above /proc/sys/fs/pipe-max-size (1 MiB unless changed); then the pipe stays as it is.
    fcntl(out_read.fd, F_SETPIPE_SZ, 1 << 20);
    Fd nul(open("/dev/null", O_RDONLY | O_CLOEXEC));
    if (nul.fd < 0) return fail("opening /dev/null: {}", os_error(errno));

    // The child is made the way posix_spawn() makes one: it borrows the server's memory until execve() and this
    // thread sleeps meanwhile (CLONE_VM | CLONE_VFORK), so starting ffmpeg costs the same whether the server holds
    // 1 GB or 100 (fork() would copy the page tables). posix_spawn() itself cannot ask the kernel to kill the child
    // when the server dies; that is the one reason this is not a call to it.
    const size_t stack_bytes = 64 << 10;
    const auto stack = std::make_unique_for_overwrite<char[]>(stack_bytes);
    Launch launch;
    launch.exe = exe8.c_str();
    launch.argv = argv.data();
    launch.fds[0] = nul.fd;
    launch.fds[1] = out_write.fd;
    launch.fds[2] = err_write.fd;
    launch.server = getpid();
    // No signal handler of the server may run in the child while the two share memory: all signals wait.
    sigset_t all, before;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &before);
    launch.signal_mask = &before;
    int pidfd_raw = -1;
    const pid_t pid = clone(launch_child, stack.get() + stack_bytes, CLONE_VM | CLONE_VFORK | CLONE_PIDFD | SIGCHLD,
                            &launch, &pidfd_raw);
    const int clone_error = errno;
    pthread_sigmask(SIG_SETMASK, &before, nullptr);
    out_write.reset();   // the child holds its own copies; EOF comes when it exits
    err_write.reset();
    nul.reset();
    if (pid < 0) return fail("starting {}: {}", exe8, os_error(clone_error));
    Fd pidfd(pidfd_raw);   // readable once the child has ended
    if (launch.error != 0) {
        siginfo_t gone{};
        while (waitid(P_PIDFD, id_t(pidfd.fd), &gone, WEXITED) != 0 && errno == EINTR) {
        }
        if (launch.error == E2BIG) {
            size_t chars = exe8.size();
            for (const auto& a : args8) chars += 1 + a.size();
            return fail("command line of {} characters is too long", chars);
        }
        return fail("starting {}: {}", exe8, os_error(launch.error));
    }

    // One loop for everything the Windows side needs three threads for: both pipes, the end of the child and the
    // time limit. Killing means the child and its whole group, at once (SIGKILL).
    ProgramResult result;
    const bool limited = timeout_ms != UINT32_MAX;   // as INFINITE on Windows
    const uint64_t deadline = sys::monotonic_ns() + ms_to_ns(timeout_ms);
    bool killed = false, exited = false;
    const auto end_child = [&] {
        if (killed) return;
        killed = true;
        kill(pid, SIGKILL);    // not reaped yet, so the number is still its own
        kill(-pid, SIGKILL);
    };
    std::vector<uint8_t> buf(size_t(1) << 20);
    while (!exited || out_read.fd >= 0 || err_read.fd >= 0) {
        int wait_ms = -1;
        if (exited) {
            wait_ms = 0;   // what the child wrote is in the pipes already: take it, wait for nobody else
        } else if (limited && !killed) {
            const uint64_t now = sys::monotonic_ns();
            if (now >= deadline) {   // looked at on every turn: a child that writes without end must not escape it
                result.timed_out = true;
                end_child();
            } else {
                wait_ms = int(std::min<uint64_t>((deadline - now + 999'999) / 1'000'000, INT_MAX));
            }
        }
        pollfd fds[3] = {{out_read.fd, POLLIN, 0}, {err_read.fd, POLLIN, 0}, {exited ? -1 : pidfd.fd, POLLIN, 0}};
        const int ready = poll(fds, 3, wait_ms);
        if (ready < 0) {
            if (errno == EINTR) continue;
            end_child();
            break;
        }
        if (ready == 0) {
            if (exited) break;   // the pipes are empty and still open: something the child started holds them
            continue;            // the time limit: the next turn sees it
        }
        if (fds[0].revents) {
            const ssize_t n = read(out_read.fd, buf.data(), buf.size());
            if (n > 0) {
                if (!result.stopped && !on_output(std::span<const uint8_t>(buf.data(), size_t(n)))) {
                    result.stopped = true;
                    end_child();
                }
            } else if (n == 0 || errno != EINTR) {
                out_read.reset();
            }
        }
        if (fds[1].revents) {
            char text[4096];
            const ssize_t n = read(err_read.fd, text, sizeof text);
            if (n > 0) {
                result.errors.append(text, size_t(n));
                if (result.errors.size() > 16384) result.errors.erase(0, result.errors.size() - 8192);
            } else if (n == 0 || errno != EINTR) {
                err_read.reset();
            }
        }
        if (fds[2].revents) exited = true;
    }
    // Whatever the child left behind in its group goes too (on Windows the job does this). The child is still a
    // zombie here, so its number cannot have gone to an unrelated group.
    kill(-pid, SIGKILL);
    siginfo_t status{};
    int waited;
    while ((waited = waitid(P_PIDFD, id_t(pidfd.fd), &status, WEXITED)) != 0 && errno == EINTR) {
    }
    if (waited == 0) {
        // Ended by us: 1, the code TerminateProcess() gives it on Windows. By another signal: 128 + its number.
        if (status.si_code == CLD_EXITED) result.exit_code = status.si_status;
        else result.exit_code = killed ? 1 : 128 + status.si_status;
    }
    return result;
}

TempFile::~TempFile() {
    if (!path_.empty()) unlink(narrow(path_).c_str());
}

Result<void> TempFile::write(std::span<const uint8_t> bytes) {
    const char* dir = std::getenv("TMPDIR");
    std::string name = dir && *dir ? dir : "/tmp";
    if (name.back() != '/') name += '/';
    name += "nbmXXXXXX";
    Fd f(mkostemp(name.data(), O_CLOEXEC));   // mode 0600: /tmp is shared, the picture is the user's
    if (f.fd < 0) return fail("creating {}: {}", name, os_error(errno));
    path_ = widen(name);   // it exists (empty): delete it from now on
    size_t done = 0;
    while (done < bytes.size()) {
        const ssize_t wrote = ::write(f.fd, bytes.data() + done, bytes.size() - done);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0) return fail("writing {}: {}", name, os_error(wrote < 0 ? errno : EIO));
        done += size_t(wrote);
    }
    return {};
}

}  // namespace fp4::media::detail
