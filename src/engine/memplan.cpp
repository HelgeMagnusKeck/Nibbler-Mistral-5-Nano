// memplan.cpp - the start's memory plan (memplan.h): the two pools' sizes, the pinned-RAM test against both limits
// Windows sets (the free RAM and the GPU's shared segment), and the sentences for a machine without the room.
// On unified memory (SystemMemory::unified, the DGX Spark under Linux) the same plan with one difference: the block
// and the pinned memory are tested against one free figure, each against what the other leaves.
#include "src/engine/memplan.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

namespace fp4::engine {

namespace {

constexpr double kGiBp = 1024.0 * 1024.0 * 1024.0;
// What the display and the driver keep of the share (~2.3 GiB of 32, lab/memory): the least share is the block plus
// this, rounded up to a step of 8 GB and at least 32 (gpu::Arena::create asks for the same).
constexpr double kShareOverheadGiB = 2.5;
// The advice's room for Windows beside the pinned memory: the RAM it and its programs hold now (at most kHeldCapGiB of
// it: the share is a setting for every day, more held now is a matter of closing programs), plus this.
constexpr double kWindowsMarginGiB = 2.0;
// The largest share the NVIDIA app sets, of the installed memory (a 64 GB laptop: 48 GB, issue #4, 2026-12-20)
constexpr double kShareCapFraction = 0.75;
// What the display keeps of a share at the least (issue #4's 48 GB share: 0.6 GiB at start; this laptop 1.2-2.3)
constexpr double kShareDisplayGiB = 1.0;
constexpr double kHeldCapGiB = 16.0;
// The same for the shared segment: what other processes have mapped now, plus this.
constexpr double kSegmentMarginGiB = 1.0;
constexpr double kNoLimit = std::numeric_limits<double>::infinity();

double gib(double bytes) { return bytes / kGiBp; }

// "Give the GPU ..." inside a sentence
std::string lower_first(std::string s) {
    if (!s.empty() && s[0] >= 'A' && s[0] <= 'Z') s[0] = static_cast<char>(s[0] - 'A' + 'a');
    return s;
}

int pages_of(double kv_gib, double page_cost) {
    return page_cost > 0 ? static_cast<int>(kv_gib * kGiBp / page_cost) : 0;
}

double segment_free(const SystemMemory& m) {
    if (m.shared_segment == 0) return kNoLimit;
    return m.shared_segment > m.shared_used ? static_cast<double>(m.shared_segment - m.shared_used) : 0.0;
}

}  // namespace

ShareAdvice share_advice(const SystemMemory& m, double device_need, double pinned_need) {
    ShareAdvice s;
    const double total = static_cast<double>(m.ram_total);
    if (m.unified) {   // no share to set: min_gb and max_gb stay 0; windows_gib is what the model needs of the memory
        s.installed_gib = gib(total);
        s.windows_gib = gib(device_need + pinned_need + kWindowsMarginGiB * kGiBp);
        return s;
    }
    const double installed = m.ram_installed > 0 ? static_cast<double>(m.ram_installed) : total + static_cast<double>(m.share);
    s.installed_gib = gib(installed);
    s.min_gb = std::max(32, static_cast<int>(std::ceil((gib(device_need) + kShareOverheadGiB) / 8.0)) * 8);
    // Past the NVIDIA app's cap the 8 GB step asks for a share it cannot set: the cap itself when the need fits it with
    // what a display keeps there (issue #4: 0.6 GiB used at start of a 48 GB share; 47.6 of 48 GB used while it ran)
    const int cap_gb = static_cast<int>(std::floor(kShareCapFraction * s.installed_gib + 0.01));
    if (s.min_gb > cap_gb && gib(device_need) + kShareDisplayGiB <= cap_gb) s.min_gb = cap_gb;
    // Windows keeps what it and its programs hold now (a smaller share does not change that) and the pinned memory
    const double held = m.ram_free > 0 && total > static_cast<double>(m.ram_free)
                            ? std::min(kHeldCapGiB * kGiBp, total - static_cast<double>(m.ram_free))
                            : 0.0;
    double ram_need = held + pinned_need + kWindowsMarginGiB * kGiBp;
    // The shared segment grows with Windows' RAM (a fixed fraction of it; ~3/4 on one machine, 1/2 on another), and
    // the pinned memory has to fit it beside what other processes have mapped.
    if (m.shared_segment > 0 && total > 0) {
        const double fraction = static_cast<double>(m.shared_segment) / total;
        ram_need = std::max(ram_need, (pinned_need + static_cast<double>(m.shared_used) + kSegmentMarginGiB * kGiBp) / fraction);
    }
    s.max_gb = static_cast<int>(std::floor(gib(installed - ram_need)));
    // The NVIDIA app offers at most 3/4 of the installed memory (issue #4, a 64 GB laptop: 50 GB entered became 48)
    s.max_gb = std::min(s.max_gb, cap_gb);
    s.windows_gib = s.installed_gib - s.max_gb;
    return s;
}

std::string share_advice_text(const SystemMemory& m, const ShareAdvice& s) {
    if (m.unified)   // nothing to set: only a machine that is too small as a whole gets a sentence
        return s.windows_gib <= s.installed_gib
                   ? std::string()
                   : std::format("This machine has too little memory for the model: it needs about {:.0f} GiB, of {:.0f} GiB",
                                 std::ceil(s.windows_gib), s.installed_gib);
    const double share = gib(static_cast<double>(m.share));
    // windows_gib is then what Windows needs (the modules less max_gb)
    if (s.max_gb < s.min_gb)
        return std::format("This PC has too little memory for the model: it needs a GPU share of at least {} GB and "
                           "about {:.0f} GB for Windows, of {:.0f} GB",
                           s.min_gb, s.windows_gib, s.installed_gib);
    // DXGI reports the share a little below the value set (~0.01 GiB): half a GB of slack either way
    if (share <= s.max_gb + 0.5 && share + 0.5 >= s.min_gb) return {};
    if (share > s.max_gb) {
        const int percent = s.installed_gib > 0 ? static_cast<int>(std::floor(100.0 * s.max_gb / s.installed_gib)) : 0;
        return std::format("Give the GPU a smaller memory share so Windows keeps more of the RAM: NVIDIA app > System > "
                           "Advanced > GPU memory, at most {} GB (about {} % of the {:.0f} GB of memory, where the slider "
                           "shows a percentage; Windows then has about {:.0f} GB), then restart the computer. The slider's "
                           "value and the share Windows applies can differ: after the restart, Task Manager > Performance "
                           "> GPU should show at most {} GB of dedicated GPU memory",
                           s.max_gb, percent, s.installed_gib, s.windows_gib, s.max_gb);
    }
    return std::format("Give the GPU a larger memory share: NVIDIA app > System > Advanced > GPU memory, at least {} GB "
                       "(at most {} GB, so Windows keeps the RAM the model needs), then restart the computer",
                       s.min_gb, s.max_gb);
}

PoolPlan plan_pool(const SystemMemory& m, const PoolAsk& a) {
    PoolPlan p;
    p.kv_auto = a.kv_gib <= 0;
    p.snapshots_auto = a.snapshots < 0;
    const double used = static_cast<double>(m.share_used);
    p.free_share = std::max(0.0, static_cast<double>(m.share) - used - a.device_before);
    // Unified memory (SystemMemory::unified): the block and the pinned memory come out of the same free memory, so
    // each is planned against what the other leaves. The pinned memory goes first at its usual size (the snapshot
    // pool as set, or the 32 of an auto pool that did not grow): the tables and buffers are not a choice, and the KV
    // pool is the part that can give way. The block may take the rest.
    const double pinned_first =
        a.pinned_tables + a.pinned_buffers + a.pinned_host + a.host_plain +
        (p.snapshots_auto ? std::clamp(std::min(a.snapshots_auto_max, kSnapAutoLarge), kSnapAutoMin, kSnapAuto) : a.snapshots) *
            a.snapshot_bytes;
    const double pool_free = std::max(0.0, static_cast<double>(m.share) - used);   // unified: all that is free now
    if (m.unified) p.free_share = std::max(0.0, p.free_share - pinned_first);

    // The KV pool: as asked, or the free share above the block and the reserve.
    std::string kv_why;
    double kv = a.kv_gib;
    if (p.kv_auto) {
        // the platform's cap: 16 GiB; unified memory: every slot's whole context and a quarter more (memplan.h)
        double platform_cap = kKvAutoMaxGiB;
        if (m.unified && a.slots > 0 && a.context > 0 && a.page_cost > 0) {
            const double all = static_cast<double>(a.slots) * std::ceil(a.context / 256.0) * a.page_cost / kGiBp;
            platform_cap = std::clamp(std::ceil(all * kKvAutoAllSlotsShare), kKvAutoMaxGiB, kKvAutoMaxUnifiedGiB);
        }
        const double cap = std::max(kKvAutoFloorGiB, std::min(a.kv_auto_max, platform_cap));
        const double base = std::min(kKvAutoMinGiB, cap);
        const double block_min = a.device_fixed + pages_of(base, a.page_cost) * a.page_cost;
        const double spare = p.free_share - block_min - kKvAutoReserveGiB * kGiBp;
        const double short_by = block_min + a.graph_bytes + kKvAutoHeadroomGiB * kGiBp - p.free_share;
        if (spare > 0) {
            kv = std::min(cap, base + spare / kGiBp);
            // unified: what grows past the usual 16 GiB leaves kUnifiedKeepGiB more to the machine's other programs
            if (kv > kKvAutoMaxGiB) kv = std::max(kKvAutoMaxGiB, std::min(kv, base + spare / kGiBp - kUnifiedKeepGiB));
            kv_why = std::format("{:.1f} GiB of the share free above the block and the {:.0f} GiB reserve{}", gib(spare),
                                 kKvAutoReserveGiB, cap < kKvAutoMaxGiB ? std::format(", at most {:.1f} GiB", cap) : "");
            if (m.unified)
                kv_why = std::format("{:.1f} GiB free above the block, the pinned memory and the {:.0f} GiB reserve{}",
                                     gib(spare), kKvAutoReserveGiB,
                                     cap != kKvAutoMaxGiB ? std::format(", at most {:.1f} GiB{}", cap,
                                                                        cap > kKvAutoMaxGiB
                                                                            ? std::format(" (every slot's context and a "
                                                                                          "quarter; {:.0f} GiB kept free)",
                                                                                          kUnifiedKeepGiB)
                                                                            : "")
                                                         : "");
        } else if (short_by > 0) {
            kv = std::max(kKvAutoFloorGiB, base - short_by / kGiBp);
            kv_why = std::format("the share is {:.2f} GiB short of a {:.0f} GiB pool", gib(short_by), base);
            if (m.unified) kv_why = std::format("the free memory is {:.2f} GiB short of a {:.0f} GiB pool", gib(short_by), base);
        } else {
            kv = base;
            kv_why = "the minimum";
        }
    }
    p.kv_gib = kv;
    p.kv_pages = pages_of(kv, a.page_cost);
    p.device_bytes = a.device_fixed + p.kv_pages * a.page_cost;
    // what the share must have free: the block, the graphs built after it, the headroom the driver keeps (memplan.h)
    p.device_need = p.device_bytes + a.graph_bytes + kKvAutoHeadroomGiB * kGiBp;

    // The snapshot pool and the pinned total: under the free RAM and the free part of the shared segment.
    const double ram_free = m.ram_free > 0 ? static_cast<double>(m.ram_free) : kNoLimit;   // no answer: no test
    const double seg_free = segment_free(m);
    // the plain host memory (PoolAsk::host_plain) is taken from the free RAM first; the GPU does not map it
    const double ram_room = ram_free < kNoLimit ? std::max(0.0, ram_free - a.host_plain) : kNoLimit;
    p.pinned_room = std::min(ram_room, seg_free);
    // unified: what the block and the memory taken before the engine leave of it
    if (m.unified && p.pinned_room < kNoLimit)
        p.pinned_room = std::max(0.0, p.pinned_room - a.device_before - p.device_bytes - a.graph_bytes);
    const double fixed = a.pinned_tables + a.pinned_buffers + a.pinned_host;
    auto need = [&](int n) { return fixed + n * a.snapshot_bytes; };
    std::string snap_why;
    int n = a.snapshots;
    if (p.snapshots_auto) {
        // 8 per slot, at least 64, half as many again with snap_stride, at most kSnapAutoMax (memplan.h)
        int want = std::max(kSnapAutoLarge, a.slots * kSnapAutoPerSlot);
        if (a.snap_stride) want += want / 2;
        want = std::min(want, kSnapAutoMax);
        const int top = std::min(a.snapshots_auto_max, want);
        const bool grew = kv > kKvAutoMinGiB;
        int g = top;
        while (grew && g > kSnapAuto && need(g) + kPinnedGrowRoomGiB * kGiBp > p.pinned_room) g = std::max(kSnapAuto, g - 16);
        if (grew && g > kSnapAuto) {
            n = g;
            snap_why = std::format("the KV pool is larger than {:.0f} GiB and the pinned room has space{}", kKvAutoMinGiB,
                                   g < top ? std::format(" for {} of {}", g, top) : "");
        } else {
            n = std::clamp(top, kSnapAutoMin, kSnapAuto);
            if (grew && top > kSnapAuto)
                snap_why = std::format("{} would leave less than {:.0f} GiB of the pinned room", std::min(top, kSnapAuto + 16),
                                       kPinnedGrowRoomGiB);
            while (n > kSnapAutoMin && need(n) > p.pinned_room) n /= 2;
            if (n < std::clamp(top, kSnapAutoMin, kSnapAuto)) snap_why = "fewer, the pinned room is short";
        }
    }
    p.snapshots = n;
    p.pinned_bytes = need(n);

    auto room_text = [&] {
        std::string t;
        if (ram_free < kNoLimit) t += std::format("free RAM {:.1f} GiB", gib(ram_free));
        if (seg_free < kNoLimit) t += std::format("{}free shared GPU memory {:.1f} GiB", t.empty() ? "" : ", ", gib(seg_free));
        return t.empty() ? std::string("no limit known") : t;
    };
    p.why = std::format("KV pool {:.2f} GiB {}{}, {} snapshots {}{}; device block {:.2f} GiB of {:.2f} GiB free in the "
                        "share, {:.2f} GiB for the CUDA graphs and {:.0f} GiB of headroom above it; pinned {:.2f} GiB ({})",
                        kv, p.kv_auto ? "auto" : "as set", kv_why.empty() ? "" : " (" + kv_why + ")", n,
                        p.snapshots_auto ? "auto" : "as set", snap_why.empty() ? "" : " (" + snap_why + ")",
                        gib(p.device_bytes), gib(p.free_share), gib(a.graph_bytes), kKvAutoHeadroomGiB,
                        gib(p.pinned_bytes), room_text());
    if (m.unified)
        p.why = std::format("unified memory, the GPU's block and the pinned memory out of one pool: KV pool {:.2f} GiB {}{}, "
                            "{} snapshots {}{}; device block {:.2f} GiB (graphs {:.2f} GiB and {:.0f} GiB of headroom above "
                            "it) + pinned {:.2f} GiB of {:.2f} GiB free ({:.2f} GiB in all)",
                            kv, p.kv_auto ? "auto" : "as set", kv_why.empty() ? "" : " (" + kv_why + ")", n,
                            p.snapshots_auto ? "auto" : "as set", snap_why.empty() ? "" : " (" + snap_why + ")",
                            gib(p.device_bytes), gib(a.graph_bytes), kKvAutoHeadroomGiB, gib(p.pinned_bytes), gib(pool_free),
                            gib(static_cast<double>(m.ram_total)));

    // What a start with the default snapshot pool needs: the advice and a refusal speak of that, not of the smallest
    // pool the auto rule tried. The device side's least is the block with the auto pool at its floor (a 32 GiB share
    // runs so with the vision tower), or with the pool as set.
    const int n_want = p.snapshots_auto ? std::max(n, kSnapAuto) : n;
    const double pinned_want = need(n_want);
    const double device_want = a.device_fixed + a.device_before + a.graph_bytes +
                               pages_of(p.kv_auto ? std::min(kKvAutoFloorGiB, kv) : kv, a.page_cost) * a.page_cost;
    p.advice = share_advice(m, device_want, pinned_want);
    p.advice_text = share_advice_text(m, p.advice);
    const std::string& advice = p.advice_text;

    // Unified memory: one refusal, with both needs against the one free figure (the block's test below is then the
    // whole test: the pinned memory was taken off the free memory first).
    if (m.unified && (p.device_need > p.free_share || p.pinned_bytes > p.pinned_room)) {
        const double free_now = pool_free;
        const double total = static_cast<double>(m.ram_total);
        p.error = std::format("not enough free memory for the model: it needs {:.1f} GiB ({:.1f} GiB for the GPU and {:.1f} "
                              "GiB of pinned memory: {:.1f} GiB of tables, {:.1f} GiB of conversation snapshots{}, {:.1f} "
                              "GiB of buffers), but only {:.1f} GiB of this machine's {:.1f} GiB are free (other programs "
                              "hold {:.1f} GiB). {}",
                              gib(p.device_need + pinned_want), gib(p.device_need), gib(pinned_want),
                              gib(a.pinned_tables), gib(n_want * a.snapshot_bytes),
                              a.pinned_host > 0 ? std::format(" and the host tier's {:.1f} GiB", gib(a.pinned_host)) : "",
                              gib(a.pinned_buffers), gib(free_now), gib(total), gib(std::max(0.0, total - free_now)),
                              advice.empty() ? "Close other programs (another Nibbler server?) and start again" : advice);
        if (advice.empty() && !p.kv_auto) p.error += ". Or give the conversation cache less memory (kvGib, --kv-gib)";
        if (advice.empty() && a.pinned_host > 0)
            p.error += ". The host tier can also be made smaller (hostCacheGib, --host-cache-gib)";
        return p;
    }
    if (p.device_need > p.free_share) {
        const bool share_small = p.device_bytes + kShareOverheadGiB * kGiBp > static_cast<double>(m.share);
        p.error = std::format("not enough GPU memory: the model needs {:.1f} GiB of the GPU's memory share ({:.1f} GiB "
                              "for its block, {:.2f} GiB for the CUDA graphs, {:.0f} GiB of headroom for the driver), but "
                              "only {:.1f} GiB of the {:.1f} GiB share are free (other programs hold {:.1f} GiB). {}{}",
                              gib(p.device_need), gib(p.device_bytes), gib(a.graph_bytes), kKvAutoHeadroomGiB,
                              gib(p.free_share), gib(static_cast<double>(m.share)),
                              gib(used + a.device_before),
                              share_small ? "" : "Close the other programs that use the GPU (another Nibbler server?) and "
                                                 "start again. ",
                              advice.empty() ? std::string(p.kv_auto ? "" : "Or give the conversation cache less memory "
                                                                            "(kvGib, --kv-gib)")
                                             : advice);
        while (!p.error.empty() && (p.error.back() == ' ' || p.error.back() == '.')) p.error.pop_back();
        // a set pool: a smaller one may fit the share as it is, whatever the advice says about the share
        if (!advice.empty() && !p.kv_auto) p.error += ". Or give the conversation cache less memory (kvGib, --kv-gib)";
        return p;
    }
    // Pinned pages cannot be paged out, so only what Windows can hand over at once counts (ullAvailPhys); and they are
    // mapped for the GPU, so they have to fit the shared segment beside what other processes have mapped.
    if (p.pinned_bytes > p.pinned_room) {
        // The same start with the gather tables in the device block (--tables-gpu, PoolAsk::tables_movable): a 64 GB
        // machine's GPU maps only about half of Windows' RAM, too little for the tables beside the rest, but its share
        // can hold them. When that start fits, or would with another share, the refusal says so first: it is the fix,
        // and the share advice of this start ("too little memory") is no longer true with it.
        std::string fix;
        if (a.tables_movable > 0) {
            PoolAsk b = a;
            b.device_fixed += a.tables_movable;
            b.pinned_tables = std::max(0.0, a.pinned_tables - a.tables_movable);
            b.tables_movable = 0;
            const PoolPlan q = plan_pool(m, b);
            const std::string start = "start with --tables-gpu (experimental; settings.json \"tablesGpu\": true)";
            if (q.ok)
                fix = std::format("{}: the {:.1f} GiB of tables then sit in the GPU's memory share, where this start has "
                                  "room (GPU memory {:.1f} GiB of {:.1f} GiB free, pinned {:.1f} GiB)",
                                  start, gib(a.tables_movable), gib(q.device_bytes), gib(q.free_share), gib(q.pinned_bytes));
            else if (q.advice.max_gb >= q.advice.min_gb && !q.advice_text.empty())
                fix = std::format("{}, so the {:.1f} GiB of tables sit in the GPU's memory share, and {}", start,
                                  gib(a.tables_movable), lower_first(q.advice_text));
        }
        auto upper_first = [](std::string s) {
            if (!s.empty() && s[0] >= 'a' && s[0] <= 'z') s[0] = static_cast<char>(s[0] - 'a' + 'A');
            return s;
        };
        const std::string parts = std::format("{:.1f} GiB of tables, {:.1f} GiB of conversation snapshots{}, {:.1f} GiB of "
                                              "buffers",
                                              gib(a.pinned_tables), gib(n_want * a.snapshot_bytes),
                                              a.pinned_host > 0 ? std::format(" and the host tier's {:.1f} GiB", gib(a.pinned_host))
                                                                : "",
                                              gib(a.pinned_buffers));
        if (seg_free < ram_room) {
            p.error = std::format("not enough memory that the GPU can map for the model: it keeps {:.1f} GiB in pinned "
                                  "Windows memory ({}), but the GPU can map only {:.1f} GiB of the {:.1f} GiB that Windows "
                                  "has (shared GPU memory), {:.1f} GiB of it free. {}",
                                  gib(pinned_want), parts, gib(static_cast<double>(m.shared_segment)),
                                  gib(static_cast<double>(m.ram_total)), gib(seg_free),
                                  !fix.empty() ? upper_first(fix) + (!advice.empty() && p.advice.max_gb >= p.advice.min_gb
                                                                         ? ". Or: " + lower_first(advice)
                                                                         : std::string())
                                  : advice.empty() ? std::string("Close the other programs that use the GPU and start again")
                                                   : advice);
        } else {
            p.error = std::format("not enough free memory (RAM) for the model: it keeps {:.1f} GiB in Windows memory ({}), "
                                  "but only {:.1f} GiB of the {:.1f} GiB that Windows has are free. Close other programs "
                                  "and start again{}",
                                  gib(pinned_want + a.host_plain),
                                  a.host_plain > 0 ? std::format("{}, and {:.1f} GiB of n-gram page cache, not pinned", parts,
                                                                 gib(a.host_plain))
                                                   : parts,
                                  gib(ram_free), gib(static_cast<double>(m.ram_total)),
                                  !fix.empty()      ? ". If that is not enough: " + fix
                                  : advice.empty() ? std::string()
                                                   : ". If that is not enough: " + lower_first(advice));
        }
        if (a.pinned_host > 0) p.error += ". The host tier can also be made smaller (hostCacheGib, --host-cache-gib)";
        if (a.host_plain > 0 && seg_free >= ram_room)
            p.error += ". The n-gram page cache can also be made smaller (--ngram-cache-mib)";
        return p;
    }
    p.ok = true;
    return p;
}

SystemMemory without_server(const SystemMemory& m, uint64_t device, uint64_t shared, uint64_t ram) {
    const auto less = [](uint64_t a, uint64_t b) { return a > b ? a - b : 0; };
    const auto more = [&](uint64_t free, uint64_t back) {
        if (free == 0) return free;   // unknown
        return m.ram_total ? std::min(m.ram_total, free + back) : free + back;
    };
    SystemMemory r = m;
    if (m.unified) {
        r.share_used = less(m.share_used, device + shared + ram);
        r.ram_free = more(m.ram_free, device + shared + ram);
    } else {
        r.share_used = less(m.share_used, device);
        r.shared_used = less(m.shared_used, shared);
        r.ram_free = more(m.ram_free, shared + ram);
    }
    return r;
}

bool memory_failure(std::string_view error) {
    return error.find("out of memory") != std::string_view::npos ||
           error.find("placement check failed") != std::string_view::npos;
}

}  // namespace fp4::engine
