// main.cpp - nibbler.exe, the server program for Mistral 5 Nano: the Nano engine (src/nano, linked when that component
// is built), or with --fake the FakeEngine, which serves every route with deterministic replies at a chosen speed.
// Images: the image encoder (src/vision's Pixtral) before the engine, or the CPU fake with --fake; --no-vision leaves
// it out. Video is refused. The Qwen engine's options (the Nibbler app passes them) are
// accepted and ignored with one note line. On Linux the program is `nibbler`; SIGINT (Ctrl+C), SIGTERM (systemd, kill)
// and SIGHUP (the terminal went away) stop it as Ctrl+C and a closed console do on Windows. Windows has no SIGTERM: a
// program without the server's console (the App, the stop script) asks for the clean stop by setting the named event
// Local\nibbler-stop-<pid>.
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/eventfd.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>

#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/json/writer.h"
#include "src/server/fake_engine.h"
#include "src/server/server.h"
#include "src/server/vision.h"
#ifdef FP4_WITH_VISION
#include "src/server/gpu_tower.h"
#include "src/vision/pixtral.h"
#include "src/vision/pixtral_kernels.h"
#endif
#include "src/text/tokenizer.h"
#ifdef FP4_WITH_NANO
#include "src/engine/memplan.h"
#include "src/gpu/gpu.h"
#include "src/nano/engine.h"
#include "src/nano/weights.h"
#endif

namespace {

#ifdef _WIN32
HANDLE g_quit = nullptr;

BOOL WINAPI on_ctrl(DWORD) {
    SetEvent(g_quit);
    return TRUE;
}

// The clean stop asked for from outside (Windows' stand-in for SIGTERM): the requests end, the engine closes, and
// with --kv-disk-dir the cached conversations are written first. A session-local name, so only programs of this
// logon session can set it; null when it cannot be made (then only Ctrl+C and killing the process stop it).
HANDLE make_stop_event() {
    const std::wstring name = L"Local\\nibbler-stop-" + std::to_wstring(GetCurrentProcessId());
    return CreateEventW(nullptr, TRUE, FALSE, name.c_str());
}

// The folder of nibbler.exe: an installed server finds its models in <exe dir>\..\models.
std::filesystem::path exe_dir() {
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (n == 0 || n >= path.size()) return {};
    path.resize(n);
    return std::filesystem::path(path).parent_path();
}
#else
// The stop signal's way to the main thread: the handler adds to this eventfd's counter and main sleeps in a read of
// it. write() is on the list of calls a signal handler may make, the counter keeps a signal that arrives before the
// read, and nothing has to be blocked: threads and the programs the server starts (ffmpeg) keep the default signal
// mask, which blocking the signals for sigwait() would have handed down to them.
int g_quit = -1;

void on_stop_signal(int) {
    const int saved = errno;   // the interrupted code may be between a call and its look at errno
    const uint64_t one = 1;
    (void)!write(g_quit, &one, sizeof one);
    errno = saved;
}

// Sleeps until SIGINT or SIGTERM (or SIGHUP, unless the program was started with it ignored, as nohup does).
// The first signal starts the clean stop; then the signals get their default action back, so a second one ends a
// stop that hangs. Returns false when the wait could not be set up.
bool wait_for_stop_signal() {
    g_quit = eventfd(0, EFD_CLOEXEC);
    if (g_quit < 0) return false;
    struct sigaction sa {};
    sa.sa_handler = on_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;   // a thread the signal lands on goes on with the call it was in
    struct sigaction hup {};
    const bool with_hup = sigaction(SIGHUP, nullptr, &hup) == 0 && hup.sa_handler != SIG_IGN;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    if (with_hup) sigaction(SIGHUP, &sa, nullptr);
    uint64_t n = 0;
    while (read(g_quit, &n, sizeof n) < 0 && errno == EINTR) {
    }
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    if (with_hup) std::signal(SIGHUP, SIG_DFL);
    return true;
}

// The folder of nibbler: an installed server finds its models in <program dir>/../models.
std::filesystem::path exe_dir() { return fp4::sys::exe_path().parent_path(); }
#endif

// The folder separator of the option texts.
#ifdef _WIN32
#define FP4_SEP "\\"
#else
#define FP4_SEP "/"
#endif

// --plan's answer when no plan can be made (no checkpoint, an option out of range): the JSON shape with ok false.
std::string plan_error(const std::string& message) {
    std::string out(message.size() * 6 + 64, '\0');
    fp4::json::Writer w(out.data(), out.size());
    w.begin_object().key("format").integer(1).key("ok").boolean(false).key("error").string(message).end_object();
    out.resize(w.size());
    return out;
}

#ifdef FP4_WITH_NANO
// What the process holds of the GPU's memory when the engine fits its context, besides the image encoder: the CUDA
// context and its first kernel code (adapter_dedicated_used counts it; --plan opens no context, so it adds this).
// Measured on this laptop, Windows, the App's settings (2026-12-23): 152-162 MiB at the fit (the start's free figure
// against the plan's without it), 154 MiB after the load (Dedicated Usage of the process less /health's device).
constexpr uint64_t kStartDevice = 160ull << 20;

// The image encoder's memory for --plan, which does not load it: Pixtral::load's layout (src/vision/pixtral.cpp) from
// params.json, the server's form (host_weights): the weights in pinned host memory; on the GPU two layer buffers, the
// zero biases and the workspace for max_patch_rows; pinned besides the weights the patch staging and the embedding
// cache. Kept in step with pixtral.cpp by hand: a start's /health "memory" checks it (src/server/README "--plan").
struct VisionBytes {
    uint64_t device = 0, pinned = 0;
};
[[maybe_unused]] fp4::Result<VisionBytes> vision_plan_bytes(const std::string& model_dir, int64_t max_patch_rows, int64_t cache_rows) {
#ifdef FP4_WITH_VISION
    auto c = fp4::vision::read_pixtral_config(model_dir);
    if (!c) return std::unexpected(c.error());
    const auto a = [](uint64_t x) { return (x + 255) / 256 * 256; };
    const uint64_t W = static_cast<uint64_t>(c->hidden), F = static_cast<uint64_t>(c->inter), E = static_cast<uint64_t>(c->lm_width);
    const uint64_t L = static_cast<uint64_t>(c->layers), K = fp4::vision::pix::kPatchK;
    const uint64_t layer = a(3 * W * W * 2) + a(W * W * 2) + a(2 * F * W * 2) + a(F * W * 2) + 2 * a(W * 4);   // one copy piece
    const uint64_t tail = a(W * 4) + a(W * 4 * W * 2) + a(E * W * 2) + a(E * E * 2);   // norm, merge, adapter: the last piece
    const uint64_t zero = a(std::max({3 * W, 2 * F, E, 4 * W}) * 4);
    const uint64_t weights = a(W * K * 2) + a(W * 4) + L * layer + tail + zero;
    const int64_t side = 2 * ((c->image_size + 2 * c->patch - 1) / (2 * c->patch));
    const uint64_t n = static_cast<uint64_t>(std::max<int64_t>(4, std::min(max_patch_rows, side * side)));
    const uint64_t work = a(n * W * 4) + 2 * a(n * W * 2) + a(n * 3 * W * 2) + a(std::max({n * 2 * F * 2, n * K * 2, n / 4 * E * 2})) +
                          a(n * 588 * 4) + zero;
    return VisionBytes{work + 2 * std::max(layer, tail),
                       weights + n * 588 * 4 + static_cast<uint64_t>(cache_rows) * fp4::server::kVisionWidth * 2};
#else   // built without src/vision: a start loads no encoder
    (void)model_dir, (void)max_patch_rows, (void)cache_rows;
    return VisionBytes{};
#endif
}

// --plan (src/server/README "--plan"): what a start with these options would take on this machine, as the Qwen
// server's --plan answers it (the Nibbler app reads it with the same parser), from the engine's own fit
// (nano::plan_start) and the machine as a start would find it: a nibbler server on `port` counted as stopped (the
// start would replace it), the image encoder and the CUDA context counted as held. No CUDA context, no weight read.
std::string plan_json(const fp4::nano::EngineOptions& es, bool vision, int64_t max_patch_rows, int64_t cache_rows, int port) {
    std::string err;
    const auto driver = fp4::gpu::check_driver();
    auto machine = fp4::gpu::system_memory();
    const std::optional<fp4::gpu::ServerProcess> running = fp4::gpu::server_on_port(port);
    if (machine && running && running->counted)
        *machine = fp4::engine::without_server(*machine, running->memory.dedicated, running->memory.shared, running->ram);
    VisionBytes vb;
    std::optional<fp4::nano::StartPlan> sp;
    if (!driver) err = driver.error().message;
    else if (!machine) err = machine.error().message;
    else if (auto v = vision ? vision_plan_bytes(es.model_dir, max_patch_rows, cache_rows) : fp4::Result<VisionBytes>(VisionBytes{}); !v)
        err = "the image encoder: " + v.error().message + " (start with --no-vision to serve text only)";
    else {
        vb = *v;
        // The memory as the start's fit finds it (engine.cpp run): the share and every process's use of it, this one's
        // encoder and context included; unified memory (the DGX Spark) takes the encoder's pinned memory from the
        // same RAM. What CUDA would say is free is not known without a context: the share's free part stands in (on
        // this laptop CUDA's figure is the larger, it counts what Windows lends beyond the share).
        fp4::nano::FitMemory fm;
        fm.unified = machine->unified;
        fm.share = machine->share;
        const uint64_t used = machine->share_used + kStartDevice + vb.device + (machine->unified ? vb.pinned : 0);
        fm.used = used;
        fm.cuda_free = machine->share > used ? machine->share - used : 0;
        auto p = fp4::nano::plan_start(es, fm);
        if (!p) err = p.error().message;
        else sp = *p;
    }
    std::string out(16384, '\0');
    fp4::json::Writer w(out.data(), out.size());
    auto sys = [&](const fp4::SystemMemory& m) {
        w.key("system").begin_object();
        w.key("gpuShare").unsigned_integer(m.share).key("gpuShareUsed").unsigned_integer(m.share_used);
        w.key("sharedGpuMemory").unsigned_integer(m.shared_segment).key("sharedGpuMemoryUsed").unsigned_integer(m.shared_used);
        w.key("ramTotal").unsigned_integer(m.ram_total).key("ramFree").unsigned_integer(m.ram_free);
        w.key("ramInstalled").unsigned_integer(m.ram_installed).key("unified").boolean(m.unified);
        // only when a server listens on the port: the figures above are as if it had stopped (counted)
        if (running) {
            w.key("runningServer").begin_object();
            w.key("pid").unsigned_integer(running->pid).key("port").integer(port).key("counted").boolean(running->counted);
            if (running->counted) {
                w.key("device").unsigned_integer(running->memory.dedicated);
                w.key("pinned").unsigned_integer(running->memory.shared).key("ram").unsigned_integer(running->ram);
            }
            w.end_object();
        }
        w.end_object();
    };
    w.begin_object().key("format").integer(1);
    if (!sp) {
        w.key("ok").boolean(false).key("error").string(err);
        if (machine) sys(*machine);
    } else {
        const fp4::nano::StartPlan& p = *sp;
        // --experts-host-gib: the start's own RAM check (nano::load), the encoder's pinned memory counted too
        bool ok = p.ok;
        std::string error = p.error;
        if (ok && p.pinned_experts)
            if (std::string why = fp4::nano::experts_host_short(*machine, p.pinned + vb.pinned, p.pinned_experts); !why.empty())
                ok = false, error = std::move(why);
        w.key("ok").boolean(ok).key("error").string(error);
        sys(*machine);
        // The GPU: the weights with the load's staging (freed after the load, counted by the fit), the engine's buffers
        // and the CUDA context, the encoder. Pinned: the mapped tables (the embedding, the K8 head with the head
        // screen), the rest (the load's read ring, the encoder's weights, staging and embedding cache)
        const uint64_t weights = p.weights + p.stage, engine = p.engine + kStartDevice;
        const uint64_t pinned = p.pinned + vb.pinned;
        w.key("need").begin_object();
        w.key("device").unsigned_integer(weights + engine + vb.device);
        w.key("deviceWeights").unsigned_integer(weights).key("deviceStaging").unsigned_integer(p.stage).key("deviceTables").integer(0);
        w.key("deviceExpertCache").unsigned_integer(p.expert_cache);   // of the weights: --experts-cache-gib
        w.key("deviceEngine").unsigned_integer(engine).key("deviceVision").unsigned_integer(vb.device);
        w.key("deviceHeadroom").unsigned_integer(p.kept);   // not in "device": the fit keeps it free above it
        w.key("engineKvPool").unsigned_integer(p.kv).key("engineSlots").unsigned_integer(p.slot_state);
        w.key("enginePrompt").unsigned_integer(p.prompt);
        w.key("engineOther").unsigned_integer(engine - p.kv - p.slot_state - p.prompt);
        w.key("pinned").unsigned_integer(pinned).key("pinnedTables").unsigned_integer(p.pinned_tables);
        w.key("pinnedExperts").unsigned_integer(p.pinned_experts);   // of the tables: --experts-host-gib
        w.key("pinnedSnapshots").integer(0).key("pinnedHostTier").integer(0);
        w.key("pinnedBuffers").unsigned_integer(pinned - p.pinned_tables).key("hostNgramCache").integer(0);
        w.key("freeShare").unsigned_integer(p.free);
        w.end_object();
        w.key("plan").begin_object();
        w.key("context").integer(p.context).key("contextAsked").integer(p.asked).key("slots").integer(p.slots);
        w.key("snapshots").integer(p.snapshots).key("snapshotsAuto").boolean(false);
        // kv_pool: the pool's tokens for all slots together, one request up to "context"
        w.key("kvTokens").integer(p.kv_pool ? static_cast<int64_t>(p.kv_tokens) : static_cast<int64_t>(p.context) * p.slots);
        w.key("kvGib").number(p.kv / 1073741824.0).key("kvPool").boolean(p.kv_pool);
        w.key("kvAuto").boolean(false).key("promptChunk").integer(p.prompt_chunk).key("bytesPerToken").unsigned_integer(p.per_token);
        w.key("why").string(p.note);
        w.end_object();
        // The share: at least what the smallest start that goes on needs, at most what leaves Windows the RAM for the
        // pinned memory (src/engine/memplan.h share_advice, the Qwen plan's rule). Linux has no share to set: unified
        // memory gets a sentence only when the machine is too small; under WSL the Windows share is out of sight
        const uint64_t before = kStartDevice + vb.device;
        const auto advice_for = [&](uint64_t need) {
            return fp4::engine::share_advice(*machine, static_cast<double>(need + before), static_cast<double>(pinned));
        };
        fp4::engine::ShareAdvice adv{};
        std::string text;
#ifndef _WIN32
        if (machine->unified)
#endif
        {
            adv = advice_for(p.least_need);
            text = fp4::engine::share_advice_text(*machine, adv);
        }
        if (text.empty() && p.ok && p.context < p.asked) {
            text = std::format("The context asked for ({}) does not fit the free GPU memory: the server takes {}", p.asked, p.context);
#ifdef _WIN32
            text += std::format(". A GPU share of at least {} GB would hold it", advice_for(p.asked_need).min_gb);
#endif
        }
        w.key("advice").begin_object();
        w.key("minShareGb").integer(adv.min_gb).key("maxShareGb").integer(adv.max_gb);
        w.key("installedGib").number(adv.installed_gib).key("text").string(text);
        w.end_object();
    }
    w.end_object();
    if (!w.ok()) return plan_error("the plan did not fit its buffer");
    out.resize(w.size());
    return out;
}
#endif

// The checkpoint's own name and the name an installation gives it, as subfolders of a models folder.
constexpr const char* kCheckpointNames[] = {"mistral-5-nano", "Mistral-5-Nano-95B-A7B-Preview"};
#ifndef NIBBLER_RELEASE
#ifdef _WIN32
#define FP4_DEV_CHECKPOINT "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview"   // this machine's copy
#else
#define FP4_DEV_CHECKPOINT "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview"   // the same copy, seen from WSL
#endif
#endif

// A checkpoint folder holds tekken.json (the fake engine needs no more) and params.json (the Nano engine's config).
bool is_checkpoint(const std::filesystem::path& dir, bool weights) {
    std::error_code ec;
    return std::filesystem::is_regular_file(dir / "tekken.json", ec) &&
           (!weights || std::filesystem::is_regular_file(dir / "params.json", ec));
}

// The last component of a folder's path (/v1/status "checkpoint": the name only, the path stays on this machine); a
// trailing separator is not a component.
std::string folder_name(std::string_view dir) {
#ifdef _WIN32
    constexpr std::string_view seps = "/\\";
#else
    constexpr std::string_view seps = "/";
#endif
    while (dir.size() > 1 && seps.find(dir.back()) != std::string_view::npos) dir.remove_suffix(1);
    const size_t cut = dir.find_last_of(seps);
    return std::string(cut == std::string_view::npos ? dir : dir.substr(cut + 1));
}

// DIR itself when it is a checkpoint, else DIR/<one of kCheckpointNames>; empty when neither is.
std::string checkpoint_in(const std::filesystem::path& dir, bool weights) {
    if (is_checkpoint(dir, weights)) return dir.string();
    for (const char* name : kCheckpointNames)
        if (is_checkpoint(dir / name, weights)) return (dir / name).string();
    return {};
}

// --ctx: the Nano engine's range (nano::open_engine clamps to it; the server refuses what lies outside)
constexpr int kCtxMin = 2, kCtxMax = 1 << 21;

// Options of the Qwen engine and its vision tower that have no meaning for Mistral 5 Nano. `value`: takes an argument.
// Accepted and ignored with one note line: the Nibbler app starts the server with its Performance switches and base
// options, and the vision switches ask for what is already so (no images).
struct QwenOption {
    std::string_view name;
    bool value;
};
constexpr QwenOption kIgnored[] = {
    {"--prompt-r16", false},    {"--prompt-gdnc", false},    {"--prompt-k4x2", false},
    {"--no-prompt-k4x2", false}, {"--prompt-a16", false},  {"--prompt-k8-min", true},
    {"--host-cache-gib", true}, {"--qsa-key16", false},    {"--image-max-pixels", true}, 
    {"--late-system-as-user", false}, {"--kv-gib", true},  {"--w4-file", true},          {"--drafter-dir", true},
    {"--prompt-hc2", false},  {"--tables-gpu", false},
    {"--prompt-slice-ms", true}, {"--no-prompt-r16", false}, {"--no-prompt-hc2", false}, {"--no-prompt-gdnc", false},
    {"--no-prompt-a16", false}, {"--no-qsa-key16", false}, {"--no-w4", false},   {"--ngram-ssd", false},
    {"--ngram-cache-mib", true},
};

void usage() {
    std::printf("nibbler %s - the Nibbler server for Mistral 5 Nano\n", fp4::server::kVersion);
    std::printf(
        "  --fake                 serve with the fake engine (no GPU); without it the Mistral 5 Nano engine (src/nano)\n"
        "  --host ADDR            listen address (127.0.0.1; 0.0.0.0 for the LAN)\n"
        "  --port N               port (8086)\n"
        "  --alias NAME           model id (mistral-5-nano)\n"
        "  --models DIR           the Mistral 5 Nano checkpoint folder (params.json, tekken.json, the shards), or a\n"
        "                         models folder holding it as DIR" FP4_SEP "mistral-5-nano or\n"
        "                         DIR" FP4_SEP "Mistral-5-Nano-95B-A7B-Preview\n"
        "                         (default: NIBBLER_MODEL_DIR, else the program's .." FP4_SEP "models, else this machine's copy)\n"
        "  --model-dir DIR        the same as --models\n"
        "  --plan                 print what a start with these options would take on this PC as one line of JSON\n"
        "                         (GPU and pinned memory, the context the engine would fit to the free GPU memory, and\n"
        "                         if it would not start, why) and end with 0 (it would start) or 1: the checkpoint's\n"
        "                         headers only, no GPU work, the model is not loaded\n"
        "  --api-key KEY          require this key on every route but /health\n"
        "  --ctx N                context in tokens per request (131072; 2 to 2097152: anything else stops the start with\n"
        "                         exit code 2). The Nano engine's caches take ctx x slots x 9,248 bytes (10,404 with\n"
        "                         --mtp); when weights and caches do not fit the free GPU memory (less 0.5 GiB) it takes\n"
        "                         the largest context that does (a multiple of 4096, at least 8192) and says so; /props\n"
        "                         and /slots show the context in effect. On unified memory (Linux, DGX Spark) the free\n"
        "                         memory is MemAvailable (the page cache counts as free) less the pinned host memory the\n"
        "                         engine takes, and 4 GiB more is kept free\n"
        "  --ctx-strict           Nano engine: a --ctx that does not fit stops the start (exit code 1, the largest\n"
        "                         context that fits named) instead of taking a smaller one, for clients set up for a\n"
        "                         fixed length\n"
        "  --slots N              requests at once (4; the Nano engine takes 1..32)\n"
        "  --no-cache             no conversation cache: every request reads its prompt from the start\n"
        "  --snapshots N          conversation cache: state snapshots per slot (2; 0..8, 28.4 MB each)\n"
        "  --snap-stride N        conversation cache: also a snapshot every N tokens of a long read (0 = off)\n"
        "  --prompt-chunk N       prompt rows per pass of the Nano engine (0: its default; up to 16384)\n"
        "  --prompt-budget N      Nano engine: prompt rows per round while other requests write (0: a whole chunk);\n"
        "                         its way of letting writers step while a long prompt is read (the Qwen server's\n"
        "                         --prompt-slice-ms slices a chunk by layers and time, which the Nano engine does not)\n"
        "  --trunk8               Nano engine: the block linears as 8-bit rows (half the bytes, numbers change slightly)\n"
        "  --router8              Nano engine, with --trunk8: the expert routers as 8-bit rows too (44 MB less read per\n"
        "                         step); with --prompt-a8 2 prompt chunks run the router and the experts' input product\n"
        "                         on 8-bit rows (faster reading). Which experts are chosen changes slightly\n"
        "  --head8                Nano engine: the output head as 8-bit rows\n"
        "  --trunk4 [GROUPS]      Nano engine: block linears as NVFP4 (4-bit codes, a scale per 16 values; numbers change\n"
        "                         more than with --trunk8): all, or some of gdp,dsa,dense,shared,latent,mtp; before\n"
        "                         --trunk8 for those it covers\n"
        "  --trunk4-skip BLOCKS   Nano engine, with --trunk4: blocks left out (e.g. 0-2,12,13,38-39; K8 with --trunk8)\n"
        "  --trunk4-file PATH     Nano engine, with --trunk4: calibrated NVFP4 values (tools/w4cal/nano_w4cal.py) for\n"
        "                         the matrices the file holds, instead of rounding them at load\n"
        "  --prompt-a8 [N]        Nano engine, with --trunk8: prompt chunks run the 8-bit block linears on 8-bit rows\n"
        "                         (int8 x int8 tensor cores: faster reading, prompt numbers change slightly; decode steps\n"
        "                         stay as they are): 1 (alone) a scale per row, 2 a scale per 32 values (closer, slower)\n"
        "  --prompt-moe4          Nano engine: prompt chunks run the routed experts on 4-bit rows (two FP4 terms per value,\n"
        "                         FP4 tensor cores: faster reading, prompt numbers change slightly; decode steps stay)\n"
        "  --prompt-t4x2          Nano engine, with --trunk4 (nothing without it): prompt chunks run the NVFP4 block\n"
        "                         linears on 4-bit rows (two FP4 terms per value, FP4 tensor cores, instead of 16-bit rows:\n"
        "                         faster reading, prompt numbers change slightly; decode steps stay)\n"
        "  --prompt-gdpc          Nano engine: prompt chunks run the GDP layers' recurrence in chunks of 16 tokens on tensor\n"
        "                         cores (faster reading, prompt numbers change slightly; decode steps and prompts of up to\n"
        "                         512 tokens stay; a continued conversation reads close to, not exactly like, a fresh one)\n"
        "  --kv8                  Nano engine: the attention caches' K and V in the model's trained FP8 form (528 instead\n"
        "                         of 1,024 bytes per layer and token: more context per slot fits)\n"
        "  --prompt-dsa8          Nano engine, with --kv8 (nothing without it): prompt chunks run the attention on 8-bit\n"
        "                         tensor cores (the FP8 caches as stored, queries and weights rounded to FP8: faster\n"
        "                         reading, prompt numbers change slightly; decode steps stay)\n"
        "  --kv-pool              Nano engine: the attention caches as one pool shared by all slots (the same tokens): a\n"
        "                         long request takes what short ones leave, one request up to all of it. It keeps more\n"
        "                         conversations than there are slots: any slot goes on with any of them, and those that\n"
        "                         begin the same share that part; old ones go when it runs full (option, default off)\n"
        "  --kv-disk-dir DIR      Nano engine: keep the cached conversations across a restart: a clean stop (Ctrl+C,\n"
        "                         SIGTERM, the stop event) writes them to DIR, a later start reads one back when a request\n"
        "                         continues it, instead of reading the whole prompt again; the same tokens. It stores\n"
        "                         what users wrote: off by default; DIR is made readable by you alone (a folder in your\n"
        "                         own profile). A file of another model, side file, option or version is deleted\n"
        "  --kv-disk-gib G        the most DIR holds, newest conversations first (default 8)\n"
        "  --moe-sparse           Nano engine: the routed experts' w2 read only the hidden units in use (about 12 %%;\n"
        "                         w2 re-laid at load; faster decode, numbers change slightly)\n"
        "  --no-expert-s2         Nano engine, with --moe-sparse: the routed experts' block scales as E4M3 bytes instead of\n"
        "                         2-bit steps over a base per row (the default: the same numbers, 4.6 GiB less memory,\n"
        "                         faster expert products)\n"
        "  --experts-host-gib G   Nano engine, with --moe-sparse: G GiB of the least chosen routed experts (3 MB each) read\n"
        "                         from pinned host memory instead of the GPU share, which keeps that much more for the\n"
        "                         context (the same numbers; slower reading, decode a little slower). The start refuses\n"
        "                         when the RAM cannot spare it and 4 GiB more (0 off)\n"
        "  --experts-cache-gib G  Nano engine, with --experts-host-gib, for a graphics card whose memory does not hold the\n"
        "                         experts: G GiB of GPU memory keep copies of the host experts in use (the same numbers;\n"
        "                         on unified memory only slower) (0 off)\n"
        "  --mtp N                Nano engine: multi-token prediction, N draft tokens per round (0..3; 0 off). The tokens\n"
        "                         are those without drafts; only the speed changes\n"
        "  --mtp-hot K            Nano engine, with --mtp: drafts scored over K frequent token ids only (32768: a draft-only\n"
        "                         copy of 1/8 of the head, 0.19 GiB; 0: the whole head)\n"
        "  --mtp-auto             Nano engine, with --mtp N: each round and request drafts 0..N tokens, as many as their\n"
        "                         own probabilities pay for against the measured cost of a draft and a verify row (with\n"
        "                         --mtp 3; tokens unchanged, only the speed changes)\n"
        "  --mtp-sample           Nano engine, with --mtp N: drafts of sampled requests (temperature > 0) drawn from the\n"
        "                         draft head's distribution and tested against the model's: more of them are kept, the\n"
        "                         text is distributed exactly as without drafts, but a seed gives another text\n"
        "  --copy N               Nano engine: copy drafts, up to N per round (2..32; 0 off): where the text repeats earlier\n"
        "                         text (rewrites, edits) a round verifies the tokens that followed it there. The tokens\n"
        "                         are those without drafts; only the speed changes\n"
        "  --copy-wide R          Nano engine, with --copy 16 or more: a copy that kept a whole window of 16+ rows may\n"
        "                         verify 64 or 128 rows (R at most; 0 off) where its expected length pays for them.\n"
        "                         Tokens unchanged, only the speed changes\n"
        "  --copy-corpus N        Nano engine, with --copy: keep N MiB (1..4096; 0 off, the default; --no-copy-corpus)\n"
        "                         of what earlier requests wrote (each behind its prompt's last new tokens) and let\n"
        "                         later requests copy drafts from it: a retried request or the same agent task sent\n"
        "                         again copies the earlier reply (the same tokens; 64 MiB hold ~1M tokens). Requests\n"
        "                         then run faster when their text matches another client's, a timing side channel\n"
        "                         between users: requests with a cache_salt neither add to it nor read from it\n"
        "  --head-screen [C]      Nano engine, with --head8: decode rows scored by a 4-bit screen of the head, the ids it\n"
        "                         cannot rule out (at most C per row, 16384) rescored exactly; the 8-bit head moves to\n"
        "                         host memory. Greedy and min-p rows with top_p 1 get the tokens of the full head\n"
        "  --build-info TEXT      /props build_info (\"basalt-compatible nibbler <version>\": llmtop reads /metrics then)\n"
        "  --answer-room N        tokens of a request's cap kept for the answer once the model thinks (-1 Basalt's\n"
        "                         rule, 0 off)\n"
        "  --thinking-loop N      this many equal tokens in a row end the thinking (256; 0 off)\n"
        "  --unknown-calls-as-text\n"
        "                         a call to a tool the request does not offer goes out as the text the model wrote\n"
        "                         ([TOOL_CALLS]name[ARGS]{...}), as up to 0.4.12; by default it is a tool call like the\n"
        "                         others, so an agent can answer that the tool does not exist\n"
        "  --allowed-host NAME    without a key: a Host name to answer besides IPs and localhost (\"*\" any)\n"
        "  --trusted-origin URL   without a key: a web page origin allowed to POST (\"*\" any)\n"
        "  --fake-think-control   fake: the engine ends the thinking itself (engine_api.h ThinkControl)\n"
        "  --fake-speed T         fake: tokens written per second per request (150)\n"
        "  --fake-read T          fake: prompt tokens read per second (6500)\n"
        "  --fake-round N         fake: tokens per round (4)\n"
        "  --fake-reply N         fake: tokens of the default answer (200)\n"
        "  --no-vision            no images: no image encoder (3.3 GiB of weights in pinned host memory, 0.8 GiB of\n"
        "                         GPU memory, the embedding cache in host memory)\n"
        "  --image-size N         the longer side pictures are scaled down to (1540, the most; 55 x 55 rows)\n"
        "  --image-cache-mib N    the embedding cache of encoder rows (256; 6 KiB per row)\n"
        "  --no-image-fetch       no downloads: http(s) image URLs are refused\n"
        "  --image-fetch-private  URLs may lead to any address. Without it the server fetches from public addresses\n"
        "                         only: a URL, or a redirect, to this machine, the local network (10/8, 172.16/12,\n"
        "                         192.168/16, fc00::/7), 100.64/10, link-local and cloud metadata (169.254/16,\n"
        "                         fe80::/10) or other special addresses is refused, also by way of a name\n"
        "Video is not served. The Qwen engine's options (--prompt-*, --prompt-slice-ms,\n"
        "--host-cache-gib, --qsa-key16, --tables-gpu, --kv-gib, --w4-file, --drafter-dir,\n"
        "--image-max-pixels, --late-system-as-user, --no-w4, --ngram-ssd, --ngram-cache-mib, the --no-\n"
        "forms of the Qwen defaults) are accepted and change nothing (one note line says which were given);\n"
        "--snapshots auto keeps Nano's default; --no-kv8 keeps Nano's caches 16-bit (its default).\n");
}

}  // namespace

int main(int argc, char** argv) {
    // The start's parts in seconds, for the line before "nibbler: Mistral 5 Nano engine" (master's issues #6/#7 asked
    // where a start's time goes)
    const auto t_main = std::chrono::steady_clock::now();
    auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    };
#ifndef _WIN32
    // A client that hangs up while it is written to must give the writer an error (EPIPE), not end the server. Set
    // before any thread starts.
    std::signal(SIGPIPE, SIG_IGN);
#endif
    fp4::server::ServerConfig cfg;
    fp4::server::FakeOptions fo;
    bool fake = false;
    bool plan = false;      // --plan: the start's memory and context as JSON, without starting
    std::string models;     // --models / --model-dir
    int prompt_chunk = 0;   // --prompt-chunk: 0 = the engine's default
    int prompt_budget = 0;  // --prompt-budget: 0 = off
    bool ctx_strict = false;              // --ctx-strict: the Nano engine refuses to start rather than shorten --ctx
    bool trunk8 = false, router8 = false, head8 = false;   // the Nano engine's 8-bit options, default off
    std::string trunk4;                   // the Nano engine's NVFP4 groups ("all" for --trunk4 alone), default none
    std::string trunk4_skip, trunk4_file; // its blocks left out, its calibrated side file
    int prompt_a8 = 0;                    // the Nano engine's int8 prompt rows (option, default off)
    bool prompt_moe4 = false;             // the Nano engine's two-term FP4 prompt expert rows (option, default off)
    bool prompt_t4x2 = false;             // the Nano engine's two-term FP4 prompt rows of its NVFP4 trunk (option, default off)
    bool prompt_gdpc = false;             // the Nano engine's chunked GDP cores in prompt chunks (option, default off)
    bool kv8 = false;                     // the Nano engine's FP8 K|V caches (option, default off)
    bool prompt_dsa8 = false;             // with kv8: the Nano engine's 8-bit prompt attention (option, default off)
    bool kv_pool = false;                 // the Nano engine's caches as one pool for all slots (option, default off)
    std::string kv_disk_dir;              // conversations kept across a restart: their folder (option, default off)
    double kv_disk_gib = 8;               // the most it holds
    bool moe_sparse = false;              // the Nano engine's sparse expert w2 (option, default off)
    bool expert_s2 = true;                // with moe_sparse: its experts' 2-bit scales (--no-expert-s2: E4M3; the same bits)
    double experts_host_gib = 0;          // with moe_sparse: its cold experts in pinned host memory (lever 58; option, 0 off)
    double experts_cache_gib = 0;         // with it: GPU memory for copies of those in use (lever 60; option, 0 off)
    std::string k8_tma;                   // --k8-tma / --no-k8-tma as given: accepted and ignored (the TMA tiles are always on)
    int mtp = 0, mtp_hot = 0;             // the Nano engine's MTP drafts (option, default off)
    bool mtp_auto = false;                // the Nano engine's draft depth by the drafts' probability (option, default off)
    bool mtp_sample = false;              // its sampled drafts for sampled requests (lever 18, option, default off)
    int copy = 0;                         // the Nano engine's copy drafts per round (option, default off)
    int copy_wide = 0;                    // its wide copy windows' rows (0, 64, 128; lever 15, option, default off)
    int copy_corpus_mib = 0;              // its copy corpus shared across requests (MiB; lever 75, option, default off)
    int head_screen = 0;                  // the Nano engine's head screen: ids rescored per row (option, default off)
    bool cache = true;                    // the conversation cache
    int snapshots = 2, snap_stride = 0;
    std::string ignored;                  // Qwen options given (one note line)
    fo.n_ctx = 131072;      // the Nano engine fits it to the free GPU memory; the fake mirrors it
    fo.slots = 4;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--fake") fake = true;
        else if (a == "--plan") plan = true;
        else if (a == "--host" && has) cfg.address = next();
        else if (a == "--port" && has) cfg.port = static_cast<uint16_t>(std::atoi(next().c_str()));
        else if (a == "--alias" && has) cfg.model_id = next();
        else if ((a == "--models" || a == "--model-dir") && has) models = next();
        else if (a == "--api-key" && has) cfg.api_key = next();
        else if (a == "--ctx" && has) {   // refused, not clamped: a client set up for a length must not get another silently
            const std::string v = next();
            int n = 0;
            const auto r = std::from_chars(v.data(), v.data() + v.size(), n);
            if (r.ec != std::errc() || r.ptr != v.data() + v.size() || n < kCtxMin || n > kCtxMax) {
                std::fprintf(stderr, "nibbler: --ctx %s: the context is a whole number of tokens from %d to %d\n", v.c_str(), kCtxMin, kCtxMax);
                return 2;
            }
            fo.n_ctx = n;
        }
        else if (a == "--ctx-strict") ctx_strict = true;
        else if (a == "--slots" && has) fo.slots = std::atoi(next().c_str());
        else if (a == "--prompt-chunk" && has) prompt_chunk = std::atoi(next().c_str());
        else if (a == "--prompt-budget" && has) prompt_budget = std::atoi(next().c_str());
        else if (a == "--trunk8") trunk8 = true;
        else if (a == "--router8") router8 = true;
        else if (a == "--head8") head8 = true;
        else if (a == "--trunk4") trunk4 = has && argv[i + 1][0] != '-' ? next() : std::string("all");
        else if (a == "--trunk4-skip" && has) trunk4_skip = next();
        else if (a == "--trunk4-file" && has) trunk4_file = next();
        else if (a == "--prompt-a8") prompt_a8 = has && argv[i + 1][0] != '-' ? std::atoi(next().c_str()) : 1;
        else if (a == "--prompt-moe4") prompt_moe4 = true;
        else if (a == "--prompt-t4x2") prompt_t4x2 = true;
        else if (a == "--prompt-gdpc") prompt_gdpc = true;
        else if (a == "--kv8") kv8 = true;
        else if (a == "--prompt-dsa8") prompt_dsa8 = true;
        else if (a == "--kv-pool") kv_pool = true;
        else if (a == "--no-kv-pool") kv_pool = false;
        else if (a == "--kv-disk-dir" && has) kv_disk_dir = next();
        else if (a == "--kv-disk-gib" && has) kv_disk_gib = std::clamp(std::atof(next().c_str()), 0.0, 65536.0);
        else if (a == "--no-kv8") kv8 = false;   // the Qwen server's form (its default is on); Nano's default stays off
        else if (a == "--moe-sparse") moe_sparse = true;
        else if (a == "--expert-s2") expert_s2 = true;
        else if (a == "--no-expert-s2") expert_s2 = false;
        else if (a == "--experts-host-gib" && has) experts_host_gib = std::atof(next().c_str());
        else if (a == "--experts-cache-gib" && has) experts_cache_gib = std::atof(next().c_str());
        else if (a == "--k8-tma" || a == "--no-k8-tma") k8_tma = a;   // the installed App 0.3.11 sends --no-k8-tma
        else if (a == "--mtp" && has) mtp = std::atoi(next().c_str());
        else if (a == "--mtp-hot" && has) mtp_hot = std::atoi(next().c_str());
        else if (a == "--mtp-auto") mtp_auto = true;
        else if (a == "--mtp-sample") mtp_sample = true;
        else if (a == "--copy" && has) copy = std::atoi(next().c_str());
        else if (a == "--copy-wide" && has) copy_wide = std::atoi(next().c_str());
        else if (a == "--copy-corpus" && has) {   // the Qwen server's option and range
            const std::string v = next();
            const bool digits = !v.empty() && v.size() <= 4 && v.find_first_not_of("0123456789") == std::string::npos;
            copy_corpus_mib = digits ? std::atoi(v.c_str()) : -1;
            if (copy_corpus_mib < 0 || copy_corpus_mib > 4096) {
                std::fprintf(stderr, "nibbler: --copy-corpus takes MiB 0..4096 (0 off), not %s\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--no-copy-corpus") copy_corpus_mib = 0;
        else if (a == "--head-screen") head_screen = has && argv[i + 1][0] != '-' ? std::atoi(next().c_str()) : 16384;
        else if (a == "--no-cache") cache = false;
        else if (a == "--snapshots" && has) {   // the Qwen server's "auto" (the app may send it): Nano's default
            const std::string v = next();
            if (v != "auto") snapshots = std::atoi(v.c_str());
        }
        else if (a == "--snap-stride" && has) snap_stride = std::atoi(next().c_str());
        else if (a == "--build-info" && has) cfg.build_info = next();
        else if (a == "--answer-room" && has) cfg.answer_room = std::atoi(next().c_str());
        else if (a == "--thinking-loop" && has) cfg.thinking_loop_tokens = std::atoi(next().c_str());
        else if (a == "--unknown-calls-as-text") cfg.unknown_calls_as_text = true;
        else if (a == "--allowed-host" && has) cfg.allowed_hosts.push_back(next());
        else if (a == "--trusted-origin" && has) cfg.trusted_origins.push_back(next());
        else if (a == "--no-vision") cfg.vision.enabled = false;
        else if (a == "--image-size" && has) cfg.vision.image_size = std::atoi(next().c_str());
        else if (a == "--image-cache-mib" && has) cfg.vision.cache_mib = std::atoll(next().c_str());
        else if (a == "--no-image-fetch") cfg.vision.image_fetch = false;
        else if (a == "--image-fetch-private") cfg.vision.fetch.allow_private = true;
        else if (a == "--fake-think-control") fo.think_control = true;
        else if (a == "--fake-speed" && has) fo.decode_tok_s = std::atof(next().c_str());
        else if (a == "--fake-read" && has) fo.prompt_tok_s = std::atof(next().c_str());
        else if (a == "--fake-round" && has) fo.tokens_per_round = std::atoi(next().c_str());
        else if (a == "--fake-reply" && has) fo.reply_tokens = std::atoi(next().c_str());
        else {
            bool known = false;
            for (const QwenOption& q : kIgnored) {
                if (a != q.name || (q.value && !has)) continue;
                if (q.value) ++i;
                ignored += " " + a;
                known = true;
            }
            if (known) continue;
            usage();
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }
    if (!ignored.empty() && !plan) std::printf("nibbler: ignored (options of the Qwen server, no meaning for Mistral 5 Nano):%s\n", ignored.c_str());
    if (!k8_tma.empty() && !plan)
        std::printf("nibbler: %s ignored: the 8-bit prompt products always run on the TMA-fed tiles (the off switch is gone)\n", k8_tma.c_str());
    if (cfg.vision.image_size < 28 || cfg.vision.image_size > fp4::media::kPixtralImageSize || cfg.vision.cache_mib < 16 ||
        cfg.vision.cache_mib > 65536) {
        std::fprintf(stderr, "nibbler: --image-size must be 28..%d and --image-cache-mib 16..65536\n", fp4::media::kPixtralImageSize);
        return 2;
    }
#ifndef FP4_WITH_NANO
    if (!fake) {
        std::fprintf(stderr, "nibbler: built without src/nano; start with --fake\n");
        return 2;
    }
#endif

    // The checkpoint folder: --models, else NIBBLER_MODEL_DIR, else <exe dir>/../models, else this machine's copy.
    const bool weights = !fake;
    std::string model_dir, missing;
    if (!models.empty()) {
        model_dir = checkpoint_in(models, weights);
        if (model_dir.empty())
            missing = std::format("no Mistral 5 Nano checkpoint in {}: it needs tekken.json{} there or in a subfolder "
                                  "mistral-5-nano or Mistral-5-Nano-95B-A7B-Preview",
                                  models, weights ? " and params.json" : "");
    } else {
        std::vector<std::filesystem::path> tried;
        if (const char* env = std::getenv("NIBBLER_MODEL_DIR"); env && *env) tried.emplace_back(env);
        if (const std::filesystem::path exe = exe_dir(); !exe.empty()) tried.push_back(exe.parent_path() / "models");
#ifndef NIBBLER_RELEASE
        tried.emplace_back(FP4_DEV_CHECKPOINT);
#endif
        for (const std::filesystem::path& p : tried)
            if (model_dir.empty()) model_dir = checkpoint_in(p, weights);
        if (model_dir.empty())
            missing = "no Mistral 5 Nano checkpoint found (NIBBLER_MODEL_DIR, the program's .." FP4_SEP "models"
#ifndef NIBBLER_RELEASE
                      ", " FP4_DEV_CHECKPOINT
#endif
                      "); give its folder with --models";
    }
    if (!plan && !missing.empty()) {
        std::fprintf(stderr, "nibbler: %s\n", missing.c_str());
        return 1;
    }

    // The image encoder's sizes (the start's and --plan's)
    const int64_t max_patch_rows = std::max<int64_t>(fp4::media::pixtral_max_patch_rows(cfg.vision.image_size), 4);
    const int64_t cache_rows = cfg.vision.cache_mib * (1 << 20) / (fp4::server::kVisionWidth * 2);
#ifdef FP4_WITH_NANO
    // The Nano engine's options (the start's and --plan's): EngineOptions rather than fp4::Settings, it carries the
    // engine's own switches (it clamps chunk and slots, and fits the context to the free GPU memory)
    fp4::nano::EngineOptions es;
    es.model_dir = model_dir;
    es.max_context = fo.n_ctx;
    es.ctx_strict = ctx_strict;
    es.slots = fo.slots;
    if (prompt_chunk > 0) es.prompt_chunk = prompt_chunk;
    es.prompt_budget = prompt_budget > 0 ? prompt_budget : 0;
    es.trunk8 = trunk8;
    es.router8 = router8;
    es.head8 = head8;
    std::string bad;   // an option out of range: exit code 2
    if (const int g = fp4::nano::parse_trunk4(trunk4); g >= 0)
        es.trunk4 = static_cast<unsigned>(g);
    else
        bad = std::format("--trunk4 {}: the groups are gdp, dsa, dense, shared, latent, mtp (or all)", trunk4);
    if (const long long b = fp4::nano::parse_blocks(trunk4_skip); b >= 0)
        es.trunk4_skip = static_cast<uint64_t>(b);
    else
        bad = std::format("--trunk4-skip {}: block numbers 0..39 and ranges, joined by commas", trunk4_skip);
    es.trunk4_file = trunk4_file;
    es.prompt_a8 = prompt_a8;
    es.prompt_moe4 = prompt_moe4;
    es.prompt_t4x2 = prompt_t4x2;
    es.prompt_gdpc = prompt_gdpc;
    es.kv8 = kv8;
    es.prompt_dsa8 = prompt_dsa8;
    es.kv_pool = kv_pool;
    es.kv_disk_dir = kv_disk_dir;
    es.kv_disk_gib = kv_disk_gib;
    es.version = fp4::server::kVersion;
    es.moe_sparse = moe_sparse;
    es.expert_s2 = expert_s2;
    if (experts_host_gib >= 0 && experts_host_gib <= 1024)
        es.experts_host = static_cast<uint64_t>(experts_host_gib * 1073741824.0);
    else
        bad = std::format("--experts-host-gib {}: GiB from 0 to 1024", experts_host_gib);
    if (experts_cache_gib >= 0 && experts_cache_gib <= 1024 && (experts_cache_gib == 0 || experts_host_gib > 0))
        es.experts_cache = static_cast<uint64_t>(experts_cache_gib * 1073741824.0);
    else
        bad = std::format("--experts-cache-gib {}: GiB from 0 to 1024, with --experts-host-gib", experts_cache_gib);
    es.mtp = mtp;
    es.mtp_hot = mtp_hot;
    es.mtp_auto = mtp_auto;
    es.mtp_sample = mtp_sample;
    es.copy = copy;
    es.copy_wide = copy_wide;
    es.copy_corpus_mib = copy_corpus_mib;
    es.head_screen = head_screen;
    es.cache = cache;
    es.snapshots = snapshots;
    es.snap_stride = snap_stride;
    if (!fake && !bad.empty()) {
        if (plan) std::printf("%s\n", plan_error(bad).c_str());
        else std::fprintf(stderr, "nibbler: %s\n", bad.c_str());
        return 2;
    }
#endif

    if (plan) {   // stdout holds the JSON alone, as the Qwen server's --plan
        if (fake) {
            std::printf("%s\n", plan_error("no memory plan for the fake engine").c_str());
            return 1;
        }
#ifdef FP4_WITH_NANO
        const std::string json = !missing.empty() ? plan_error(missing)
                                                  : plan_json(es, cfg.vision.enabled, max_patch_rows, cache_rows, cfg.port);
        std::printf("%s\n", json.c_str());
        return json.find("\"ok\":true") != std::string::npos ? 0 : 1;
#else
        std::printf("%s\n", plan_error("built without the Nano engine: --fake only").c_str());
        return 1;
#endif
    }

    std::printf("nibbler: checkpoint %s\n", model_dir.c_str());
    std::fflush(stdout);
    const double t_files = since(t_main);

    fp4::text::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) {
        std::fprintf(stderr, "nibbler: tokenizer (%s): %s\n", model_dir.c_str(), err.c_str());
        return 1;
    }
    const double t_tok = since(t_main);
#ifdef FP4_WITH_NANO
    // The GPU before the encoder and the engine (the process's first CUDA call; the engine calls it again)
    if (!fake && cfg.vision.enabled) {
        if (auto d = fp4::gpu::start(); !d) {
            std::fprintf(stderr, "nibbler: %s\n", d.error().message.c_str());
            return 1;
        }
    }
#endif
    // The encoder first: it must outlive the engine (a running request holds rows of its cache), and it is allocated
    // before the engine fits its context to the free GPU memory.
    std::unique_ptr<fp4::server::TowerBackend> tower;
    if (cfg.vision.enabled) {
        if (fake) {
            tower = fp4::server::make_fake_tower(cache_rows, max_patch_rows);
        } else {
#ifdef FP4_WITH_VISION
            auto t = fp4::server::open_gpu_tower({model_dir, max_patch_rows, cache_rows});
            if (!t) {
                std::fprintf(stderr, "nibbler: the image encoder did not start: %s (start with --no-vision to serve text only)\n",
                             t.error().message.c_str());
                return 1;
            }
            tower = std::move(*t);
#else
            std::printf("nibbler: built without src/vision: images are off\n");
#endif
        }
        const char* urls = !cfg.vision.image_fetch          ? "refused (--no-image-fetch)"
                           : cfg.vision.fetch.allow_private ? "fetched from any address (--image-fetch-private)"
                                                            : "fetched from public addresses";
        if (tower) std::printf("nibbler: vision: %s; pictures scaled to at most %d pixels a side; http(s) URLs %s\n",
                               tower->describe().c_str(), cfg.vision.image_size, urls);
    } else {
        std::printf("nibbler: vision off (--no-vision)\n");
    }
    std::fflush(stdout);
    const double t_tower = since(t_main);
    (void)t_tower;
    std::unique_ptr<fp4::Engine> engine;
    if (fake) {
        cfg.model_path = model_dir + " (fake engine)";
        engine = std::make_unique<fp4::server::FakeEngine>(tok, fo);
    } else {
#ifdef FP4_WITH_NANO
        // the engine fits the context to the free GPU memory: status().n_ctx is the one in effect
        es.tokenizer = &tok;   // the copy views (levers 83-85); tok outlives the engine
        auto e = fp4::nano::open_engine(es);
        if (!e) {
            std::fprintf(stderr, "nibbler: the engine did not start: %s\n", e.error().message.c_str());
            return 1;
        }
        engine = std::move(*e);
        cfg.model_path = model_dir;
        cfg.checkpoint = folder_name(model_dir);
        cfg.held_memory = [] { return fp4::gpu::held(); };
#endif
    }
    const double t_engine = since(t_main);
    (void)prompt_chunk;
    (void)ctx_strict;
    (void)prompt_budget;
    (void)trunk8;
    (void)router8;
    (void)head8;
    (void)trunk4;
    (void)trunk4_skip;
    (void)trunk4_file;
    (void)prompt_a8;
    (void)prompt_moe4;
    (void)prompt_t4x2;
    (void)prompt_gdpc;
    (void)kv8;
    (void)prompt_dsa8;
    (void)kv_pool;
    (void)kv_disk_gib;
    (void)moe_sparse;
    (void)expert_s2;
    (void)experts_host_gib;
    (void)experts_cache_gib;
    (void)mtp;
    (void)mtp_hot;
    (void)mtp_auto;
    (void)mtp_sample;
    (void)copy;
    (void)copy_wide;
    (void)copy_corpus_mib;
    (void)head_screen;
    (void)cache;
    (void)snapshots;
    (void)snap_stride;
    fp4::server::ApiServer server(cfg, *engine, tok, tower.get());
    if (!server.start()) {
        std::fprintf(stderr, "nibbler: %s\n", server.error());
        return 1;
    }
    std::printf("nibbler: start %.2f s: checkpoint folder %.2f, tokenizer %.2f, engine %.2f, listening %.2f\n", since(t_main),
                t_files, t_tok - t_files, t_engine - t_tok, since(t_main) - t_engine);
    if (fake)
        std::printf("nibbler: fake engine, %s on http://%s:%u, %d slots, context %d, %.0f tok/s, read %.0f tok/s\n",
                    cfg.model_id.c_str(), cfg.address.c_str(), server.port(), fo.slots, fo.n_ctx, fo.decode_tok_s,
                    fo.prompt_tok_s);
    else
        std::printf("nibbler: Mistral 5 Nano engine, %s on http://%s:%u, context %d, %d slot(s)%s%s%s%s%s%s%s%s%s%s%s%s%s%s\n", cfg.model_id.c_str(),
                    cfg.address.c_str(), server.port(), engine->status().n_ctx, engine->status().total_slots,
                    trunk8 ? router8 ? ", trunk8, router8" : ", trunk8" : "", trunk8 && prompt_a8 > 0 ? ", prompt_a8" : "", prompt_moe4 ? ", prompt_moe4" : "", head8 ? ", head8" : "",
                    head8 && head_screen > 0 ? ", head screen" : "", trunk4.empty() ? "" : ", trunk4 ", trunk4.c_str(),
                    !trunk4.empty() && prompt_t4x2 ? ", prompt_t4x2" : "", prompt_gdpc ? ", prompt_gdpc" : "", kv8 ? ", kv8" : "", kv8 && prompt_dsa8 ? ", prompt_dsa8" : "", kv_pool ? ", kv pool" : "",
                    mtp > 0 && mtp_auto ? ", mtp auto" : "", mtp > 0 && mtp_sample ? ", mtp sample" : "");
    std::fflush(stdout);
#ifdef _WIN32
    g_quit = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    SetConsoleCtrlHandler(on_ctrl, TRUE);
    if (HANDLE stop = make_stop_event()) {
        const HANDLE both[2] = {g_quit, stop};
        WaitForMultipleObjects(2, both, FALSE, INFINITE);
    } else {
        WaitForSingleObject(g_quit, INFINITE);
    }
#else
    if (!wait_for_stop_signal()) {
        std::fprintf(stderr, "nibbler: the wait for a stop signal could not be set up (%s)\n", std::strerror(errno));
        server.stop(2000);
        return 1;
    }
#endif
    std::printf("nibbler: stopping\n");
    server.stop(2000);
    return 0;
}
