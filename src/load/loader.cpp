// loader.cpp - the read loop: unbuffered reads (16 in flight) into a ring of 24 pinned mapped buffers; each
// completed block gets its piece table and one conversion kernel; a buffer is read into again once its kernel is
// done. The buffers not in flight let the disk keep going while the GPU converts.
#include <chrono>
#include <cstring>
#include <deque>
#include <format>
#ifndef _WIN32
#include <atomic>
#include <cstdlib>
#include <thread>
#endif

#include "src/load/convert.h"
#include "src/load/loader.h"
#include "src/load/reader.h"

namespace fp4::load {

namespace {

using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

uint32_t gpu_layout(Layout l) {
    return l == Layout::fp4_codes ? kFp4Codes : l == Layout::fp4_scales ? kFp4Scales : kAsStored;
}

}  // namespace

Result<std::unique_ptr<Weights>> load(LoadPlan&& plan, gpu::Arena& arena, cudaStream_t stream) {
    const auto t0 = Clock::now();
    std::unique_ptr<Weights> w(new Weights());
    w->plan_ = std::move(plan);
    LoadPlan& p = w->plan_;
    LoadStats& st = w->stats_;
    auto mark = [&](const char* what) { st.marks.emplace_back(what, seconds(t0, Clock::now())); };

    // 1. Device regions first, in one pass (design F2).
    for (Region& r : p.regions) {
        if (r.where != Where::device) continue;
        auto span = arena.device(r.bytes, 256, r.tag);
        if (!span) return std::unexpected(span.error());
        r.ptr = span->ptr;
        st.device_bytes += r.bytes;
    }
    mark("device regions");

    // 2. Mapped regions. cudaHostAlloc holds the CUDA context while it pins (0.6-2 s for the 19 GiB n-gram
    // table), so a helper thread would not overlap it with the read loop's kernel launches: done here, first.
#ifdef _WIN32
    for (Region& r : p.regions) {
        if (r.where != Where::mapped || r.bytes == 0) continue;   // 0: the n-gram table under --ngram-ssd
        auto span = arena.mapped(r.bytes, r.tag);
        if (!span) return std::unexpected(span.error());
        r.ptr = span->dev;
        r.host = span->host;
        st.mapped_bytes += r.bytes;
    }
    st.mapped_alloc_s = seconds(t0, Clock::now());
    mark("mapped regions");
#else
    // Linux: the pages are faulted in by threads and then registered (Arena::mapped), by default on a helper thread
    // while the loop below reads the blocks that only fill device regions; the blocks with a piece in a mapped region
    // wait for it. At worst that is pinning first (fast reads wait for it; cudaHostRegister holds the loader's CUDA
    // calls only while it runs). On a GB10 with a ~1 GB/s disk (issue #6, two starts each) it hid the 4.3-5.8 s of
    // pinning: start 49.7-49.8 s against 52.6-53.7 s, reads waited 0 s. NIBBLER_PIN_OVERLAP=0: pinning first.
    st.pin_how = arena.pin_how();
    bool overlap = true;
    if (const char* e = std::getenv("NIBBLER_PIN_OVERLAP"); e && *e) {
        if (std::string_view(e) != "0" && std::string_view(e) != "1") return fail("NIBBLER_PIN_OVERLAP: {} (0 or 1)", e);
        overlap = std::string_view(e) == "1";
    }
    auto pin_all = [&p, &arena, &st]() -> Result<void> {
        for (Region& r : p.regions) {
            if (r.where != Where::mapped || r.bytes == 0) continue;   // 0: the n-gram table under --ngram-ssd
            auto span = arena.mapped(r.bytes, r.tag);
            if (!span) return std::unexpected(span.error());
            r.ptr = span->dev;
            r.host = span->host;
            st.mapped_bytes += r.bytes;
        }
        return {};
    };
    Result<void> pin_result;
    double pin_end_s = 0;
    std::atomic<bool> pinned{false};
    std::jthread helper;   // joined before anything it uses goes out of scope (declared after them)
    if (!overlap) {
        FP4_TRY(pin_all());
        st.mapped_alloc_s = seconds(t0, Clock::now());
        mark("mapped regions");
    } else {
        st.pin_how += ", beside the reads";
        helper = std::jthread([&] {
            const auto a = Clock::now();
            pin_result = pin_all();
            st.mapped_alloc_s = seconds(a, Clock::now());
            pin_end_s = seconds(t0, Clock::now());
            pinned.store(true, std::memory_order_release);
        });
    }
#endif

    // 3. The read ring and the piece tables (pinned mapped: the disk writes the ring, the GPU reads both).
    const uint32_t buffers = p.options.slots, block = p.options.block_bytes;
    const uint32_t in_flight = std::min(p.options.in_flight, buffers);
    const uint32_t table_bytes = static_cast<uint32_t>((std::max<uint32_t>(p.max_pieces, 1) * sizeof(GpuPiece) + 4095) & ~4095u);
    auto ring = arena.mapped(static_cast<size_t>(buffers) * block, "loader: read ring");
    if (!ring) return std::unexpected(ring.error());
    auto tables = arena.mapped(static_cast<size_t>(buffers) * table_bytes, "loader: piece tables");
    if (!tables) return std::unexpected(tables.error());
    auto queue = ReadQueue::open(p.files, buffers);
    if (!queue) return std::unexpected(queue.error());
    std::vector<cudaEvent_t> events(buffers, nullptr);
    struct EventGuard {
        std::vector<cudaEvent_t>& e;
        ~EventGuard() {
            for (cudaEvent_t x : e)
                if (x) cudaEventDestroy(x);
        }
    } event_guard{events};
    for (auto& e : events) FP4_CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    mark("ring and files");

    // 4. The read loop.
    auto* ring_host = static_cast<uint8_t*>(ring->host);
    auto* ring_dev = static_cast<uint8_t*>(ring->dev);
    auto* table_host = static_cast<uint8_t*>(tables->host);
    auto* table_dev = static_cast<uint8_t*>(tables->dev);
    std::vector<uint32_t> buffer_chunk(buffers, 0);
    std::deque<uint32_t> free_buffers, converting;   // converting: oldest first
    for (uint32_t b = 0; b < buffers; ++b) free_buffers.push_back(b);
    const size_t n = p.chunks.size();
    size_t next = 0, done = 0;
    uint32_t reading = 0;
    // The order the chunks are read in: as planned, or with the overlap the device-only chunks first.
    std::vector<uint32_t> order;
#ifndef _WIN32
    size_t first_mapped = n;   // order[first_mapped..] need the mapped regions
    if (overlap) {
        order.reserve(n);
        std::vector<uint32_t> later;
        for (uint32_t c = 0; c < n; ++c) {
            bool mapped = false;
            for (uint32_t k = 0; k < p.chunks[c].pieces && !mapped; ++k)
                mapped = p.regions[p.pieces[p.chunks[c].first_piece + k].region].where == Where::mapped;
            (mapped ? later : order).push_back(c);
        }
        first_mapped = order.size();
        order.insert(order.end(), later.begin(), later.end());
    }
    // Whether the mapped regions are there; `wait`: wait for the helper if not.
    auto pins_ready = [&](bool wait) -> Result<bool> {
        if (!helper.joinable()) return true;
        if (!wait && !pinned.load(std::memory_order_acquire)) return false;
        const auto a = Clock::now();
        helper.join();
        st.pin_wait_s = seconds(a, Clock::now());
        FP4_TRY(pin_result);
        st.marks.emplace_back("mapped regions", pin_end_s);
        return true;
    };
#endif

    // Moves buffers whose conversion has finished to the free list; with `block`, waits for the oldest if none is.
    auto reclaim = [&](bool wait_for_one) -> Result<void> {
        while (!converting.empty()) {
            const uint32_t b = converting.front();
            cudaError_t e = cudaEventQuery(events[b]);
            if (e == cudaErrorNotReady && wait_for_one && free_buffers.empty()) {
                const auto a = Clock::now();
                e = cudaEventSynchronize(events[b]);
                st.gpu_wait_s += seconds(a, Clock::now());
            }
            if (e == cudaErrorNotReady) break;
            FP4_TRY(gpu::check(e, "conversion kernel"));
            converting.pop_front();
            free_buffers.push_back(b);
        }
        return {};
    };
    auto issue = [&]() -> Result<void> {
        while (reading < in_flight && next < n) {
#ifndef _WIN32
            if (next >= first_mapped) {
                auto ready = pins_ready(reading == 0);   // nothing in flight: the loop has nothing else to wait for
                if (!ready) return std::unexpected(ready.error());
                if (!*ready) break;
            }
#endif
            if (free_buffers.empty()) FP4_TRY(reclaim(reading == 0));
            if (free_buffers.empty()) break;
            const uint32_t b = free_buffers.front();
            free_buffers.pop_front();
            const size_t ci = order.empty() ? next : order[next];
            ++next;
            const Chunk& c = p.chunks[ci];
            buffer_chunk[b] = static_cast<uint32_t>(ci);
            FP4_TRY(queue.value()->submit(c.file, c.offset, c.bytes, ring_host + static_cast<size_t>(b) * block, b));
            ++reading;
        }
        return {};
    };

    const auto io_start = Clock::now();
    FP4_TRY(issue());
    std::vector<ReadQueue::Done> completions(buffers);
    auto io_end = io_start;
    while (done < n) {
        auto got = queue.value()->wait(completions);
        if (!got) return std::unexpected(got.error());
        for (size_t i = 0; i < *got; ++i) {
            const ReadQueue::Done& d = completions[i];
            const uint32_t b = d.tag;
            --reading;
            const Chunk& c = p.chunks[buffer_chunk[b]];
            if (d.error || d.bytes < c.need)
                return fail("read of {} at {} returned {} of {} bytes (error {})", p.files[c.file].string(), c.offset,
                            d.bytes, c.need, d.error);
            auto* table = reinterpret_cast<GpuPiece*>(table_host + static_cast<size_t>(b) * table_bytes);
            for (uint32_t k = 0; k < c.pieces; ++k) {
                const Piece& pc = p.pieces[c.first_piece + k];
                table[k] = GpuPiece{reinterpret_cast<uint64_t>(p.regions[pc.region].ptr) + pc.dst_offset, pc.tofs, pc.src,
                                    pc.bytes, gpu_layout(pc.layout), pc.cols};
            }
            FP4_CUDA(enqueue_convert(reinterpret_cast<const GpuPiece*>(table_dev + static_cast<size_t>(b) * table_bytes),
                                     c.pieces, ring_dev + static_cast<size_t>(b) * block, stream));
            FP4_CUDA(cudaEventRecord(events[b], stream));
            converting.push_back(b);
            st.read_bytes += c.bytes;
            if (++done == n) io_end = Clock::now();
        }
        FP4_TRY(reclaim(false));
        FP4_TRY(issue());
    }
    st.io_s = seconds(io_start, io_end);
    st.chunks = static_cast<uint32_t>(n);
#ifndef _WIN32
    st.read_path = queue.value()->how();
    FP4_TRY(pins_ready(true));   // no mapped region at all (not so for this model): the helper is still joined
#endif
    st.marks.emplace_back("last read done", seconds(t0, io_end));

    // 5. Tensor references; host copies of the small constants and of the expert scalars.
    FP4_CUDA(cudaStreamSynchronize(stream));
    mark("conversions done");
    w->scale2_host_.resize(p.regions[p.expert_scale2].bytes / 4);
    w->input_scale_host_.resize(p.regions[p.expert_input_scale].bytes / 4);
    FP4_CUDA(cudaMemcpy(w->scale2_host_.data(), p.regions[p.expert_scale2].ptr, p.regions[p.expert_scale2].bytes, cudaMemcpyDeviceToHost));
    FP4_CUDA(cudaMemcpy(w->input_scale_host_.data(), p.regions[p.expert_input_scale].ptr, p.regions[p.expert_input_scale].bytes,
                        cudaMemcpyDeviceToHost));
    auto make_refs = [&](const model::TensorIndex& idx, const std::vector<Placed>& placed, std::vector<WeightRef>& out) -> Result<void> {
        out.resize(idx.tensors().size());
        for (size_t i = 0; i < out.size(); ++i) {
            const Placed& pl = placed[i];
            WeightRef& ref = out[i];
            ref.info = &idx.tensors()[i];
            ref.where = pl.where;
            ref.layout = pl.layout;
            if (pl.where == Where::skip) continue;
            const Region& r = p.regions[pl.region];
            ref.ptr = static_cast<uint8_t*>(r.ptr) + pl.offset;
            if (r.host) {
                ref.host = static_cast<uint8_t*>(r.host) + pl.offset;
            } else if (pl.region == p.expert_scale2) {
                ref.host = w->scale2_host_.data() + pl.offset / 4;
            } else if (pl.region == p.expert_input_scale) {
                ref.host = w->input_scale_host_.data() + pl.offset / 4;
            } else if (ref.info->bytes <= 4096 && (ref.info->dtype == model::DType::i64 || ref.info->dtype == model::DType::f32)) {
                // small values the host needs (PLE hash constants, the n-gram scale)
                std::vector<uint8_t>& v = w->constants_.emplace_back(ref.info->bytes);
                FP4_CUDA(cudaMemcpy(v.data(), ref.ptr, v.size(), cudaMemcpyDeviceToHost));
                ref.host = v.data();
            }
        }
        return {};
    };
    FP4_TRY(make_refs(p.main, p.main_placed, w->main_));
    if (!p.drafter_placed.empty()) FP4_TRY(make_refs(p.drafter, p.drafter_placed, w->drafter_));
    const auto t1 = Clock::now();
    mark("references");
    st.tail_s = seconds(io_end, t1);
    st.total_s = seconds(t0, t1);
    return w;
}

// ------------------------------------------------------------------------------------------------ Weights

const WeightRef* Weights::find(std::string_view name) const {
    const model::TensorInfo* t = plan_.main.find(name);
    return t ? &main_[static_cast<size_t>(t - plan_.main.tensors().data())] : nullptr;
}

const WeightRef* Weights::find_drafter(std::string_view name) const {
    if (drafter_.empty()) return nullptr;
    const model::TensorInfo* t = plan_.drafter.find(name);
    return t ? &drafter_[static_cast<size_t>(t - plan_.drafter.tensors().data())] : nullptr;
}

ExpertLayer Weights::experts(int layer) const {
    const model::TextConfig& c = plan_.config;
    ExpertLayer x;
    x.hidden = c.hidden;
    x.intermediate = c.moe_intermediate;
    x.rows_gate_up = 2 * c.moe_intermediate;
    x.code_stride = 3ull * c.moe_intermediate * c.hidden / 2;
    x.scale_stride = 3ull * c.moe_intermediate * c.hidden / 16;
    x.down_codes = 1ull * c.moe_intermediate * c.hidden;
    x.down_scales = 1ull * c.moe_intermediate * c.hidden / 8;
    if (layer < 0 || layer >= c.layers) return x;
    const uint64_t first = static_cast<uint64_t>(layer) * c.experts;
    x.codes = static_cast<const uint8_t*>(plan_.regions[plan_.expert_codes].ptr) + first * x.code_stride;
    x.scales = static_cast<const uint8_t*>(plan_.regions[plan_.expert_scales].ptr) + first * x.scale_stride;
    x.scale2 = static_cast<const float*>(plan_.regions[plan_.expert_scale2].ptr) + first * 3;
    x.input_scale = static_cast<const float*>(plan_.regions[plan_.expert_input_scale].ptr) + first * 3;
    x.scale2_host = std::span<const float>(scale2_host_).subspan(first * 3, static_cast<size_t>(c.experts) * 3);
    x.input_scale_host = std::span<const float>(input_scale_host_).subspan(first * 3, static_cast<size_t>(c.experts) * 3);
    return x;
}

model::MatrixDesc Weights::matrix(std::string_view name) const {
    model::MatrixDesc m;
    const WeightRef* r = find(name);
    if (!r || r->where == Where::skip || r->info->ndim != 2) return m;
    if (r->layout == Layout::as_stored && r->info->dtype == model::DType::bf16) {
        m.fmt = model::Format::bf16;
        m.rows = static_cast<int>(r->info->shape[0]);
        m.cols = static_cast<int>(r->info->shape[1]);
        m.w = r->ptr;
        return m;
    }
    if (r->layout != Layout::fp4_codes) return m;
    const std::string base(name.substr(0, name.size() - std::string_view("weight").size()));
    const WeightRef* s = find(base + "weight_scale");
    const WeightRef* g = find(base + "weight_scale_2");
    if (!s || !g) return m;
    const size_t gi = static_cast<size_t>((static_cast<const uint8_t*>(g->ptr) -
                                           static_cast<const uint8_t*>(plan_.regions[plan_.expert_scale2].ptr)) / 4);
    m.fmt = model::Format::nvfp4_frag;
    m.rows = static_cast<int>(r->info->shape[0]);
    m.cols = static_cast<int>(r->info->shape[1] * 2);
    m.w = r->ptr;
    m.scale = s->ptr;
    m.scale2 = scale2_host_[gi];
    return m;
}

}  // namespace fp4::load
