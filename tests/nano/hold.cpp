// hold.cpp - nano_hold: reads one group of Flash's weights once and keeps it on the GPU for other processes
// (src/nano/hold.h), so an engine restarts in seconds however slow the disk is. Runs until SIGTERM.
//   nano_hold experts|trunk <socket> --models DIR --vq DIR [--vq-r13] [--mtp] [--blocks N] [--trunk8] [--head8]
//             [--head-screen] [--trunk4 G] [--trunk4-file F] [--trunk4-skip B] [--t4-rtn]
// then NIBBLER_NANO_HOLD=<socket>,<socket> for nano_run, nano_golden, the server .. with the same options.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/hold.h"
#include "src/nano/vq_load.h"
#include "src/nano/weights.h"

using namespace fp4;

int main(int argc, char** argv) {
    auto fail = [](const std::string& m) { return std::fprintf(stderr, "FAIL %s\n", m.c_str()), 1; };
    if (argc < 3) return fail("usage: nano_hold experts|trunk <socket> [options]");
    const std::string what = argv[1], sock = argv[2];
    std::string models;
    nano::PlanOptions o;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--models") models = next();
        else if (a == "--vq") o.vq_dir = next();
        else if (a == "--vq-r13") o.vq_residual = false;
        else if (a == "--vq-hot") o.vq_hot = next();
        else if (a == "--mtp") o.mtp = true;
        else if (a == "--blocks") o.end_block = std::atoi(next().c_str()), o.head = 1;
        else if (a == "--trunk8") o.trunk8 = true;
        else if (a == "--head8") o.head8 = true;
        else if (a == "--head-screen") o.head_screen = true;
        else if (a == "--trunk4") o.trunk4 = static_cast<unsigned>(std::max(0, nano::parse_trunk4(next())));
        else if (a == "--trunk4-file") o.trunk4_file = next();
        else if (a == "--trunk4-skip") o.trunk4_skip = static_cast<uint64_t>(std::max(0LL, nano::parse_blocks(next())));
        else if (a == "--t4-rtn") o.t4_search = false;
        else return fail("unknown argument " + a);
    }
    if (what != "experts" && what != "trunk") return fail("experts or trunk");
    unsetenv("NIBBLER_NANO_HOLD");
    if (auto dev = gpu::start(); !dev) return fail(dev.error().message);
    auto plan = nano::make_plan(models, o);
    if (!plan) return fail(plan.error().message);
    const bool ex = what == "experts";
    auto block = nano::hold::Block::create(ex ? plan->vq.bytes : plan->trunk_bytes(), ex ? plan->experts_key : plan->trunk_key);
    if (!block) return fail(block.error().message);
    std::shared_ptr<nano::hold::Block> b = std::move(*block);
    std::printf("%s: %.2f GiB, reading\n", what.c_str(), b->bytes() / 1073741824.0);
    std::fflush(stdout);
    auto stream = gpu::Stream::create();
    if (!stream) return fail(stream.error().message);
    double sec = 0;
    if (ex) {
        auto l = nano::vq::load(plan->vq, static_cast<uint8_t*>(b->base()), nullptr, stream->get());
        if (!l) return fail(l.error().message);
    } else {
        plan->held_trunk = b, plan->hold_fill = true;
        auto arena = gpu::Arena::create(plan->device_bytes());
        if (!arena) return fail(arena.error().message);
        auto w = nano::load(std::move(*plan), **arena, stream->get());
        if (!w) return fail(w.error().message);
        sec = (*w)->stats.total_s;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("the device");
    std::printf("held at %s (%.0f s)\n%s\n", sock.c_str(), sec, b->key().c_str());
    std::fflush(stdout);
    if (auto r = b->serve(sock); !r) return fail(r.error().message);
    return 0;
}
