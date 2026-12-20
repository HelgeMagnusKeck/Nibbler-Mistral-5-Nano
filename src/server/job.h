// job.h - the Sink of one request: the launch thread hands it ids, logprobs, progress and the end, which it copies
// under a short lock and announces through an address the connection thread waits on (WaitOnAddress). So the launch
// thread never waits for a client (S14 fact 7), and the connection thread turns tokens into events at its own pace.
// On Linux the wait is a futex on the same word.
#pragma once

#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <atomic>
#include <cstdint>
#include <mutex>
#include <span>
#include <vector>

#include "src/server/engine_api.h"

namespace fp4::server {

class Job final : public Sink {
public:
    static constexpr uint32_t kDone = 0xFFFFFFFFu;

    void progress(const Progress& p) override {
        {
            std::lock_guard lock(mu_);
            progress_ = p;
            has_progress_ = true;
        }
        signal();
    }

    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) override {
        {
            std::lock_guard lock(mu_);
            ids_.insert(ids_.end(), ids.begin(), ids.end());
            info_.insert(info_.end(), info.begin(), info.end());
        }
        signal();
    }

    // The last write to this object is the store of kDone; WakeByAddressAll only uses the address as a key, so the
    // connection thread may free the Job as soon as it reads kDone.
    void done(Finish why) override {
        {
            std::lock_guard lock(mu_);
            finish_ = why;
        }
        word_.store(kDone, std::memory_order_release);
#ifdef _WIN32
        WakeByAddressAll(&word_);
#else
        sys::wake_all(&word_);   // a private futex wake looks the address up as a key too, it never reads the word
#endif
    }

    // What arrived since the last take. `ids` and `info` are swapped with the caller's (cleared) vectors.
    struct Batch {
        std::vector<int32_t> ids;
        std::vector<TokenInfo> info;
        bool has_progress = false;
        Progress progress;
        bool done = false;
        Finish finish;
    };

    // Waits up to `ms` for news (returns at once if there is some), then takes it.
    void wait_take(Batch& b, uint32_t ms) {
        uint32_t seen = word_.load(std::memory_order_acquire);
        if (seen == seen_ && seen != kDone) {
#ifdef _WIN32
            WaitOnAddress(&word_, &seen, sizeof seen, ms);
#else
            // The same protocol: sleep only while the 32-bit word still holds `seen` (the kernel compares under the
            // futex's lock, so a signal between the load above and this call is not lost).
            sys::wait_on_word(&word_, seen, static_cast<int>(ms));
#endif
            seen = word_.load(std::memory_order_acquire);
        }
        seen_ = seen;
        b.ids.clear();
        b.info.clear();
        std::lock_guard lock(mu_);
        b.ids.swap(ids_);
        b.info.swap(info_);
        b.has_progress = has_progress_;
        b.progress = progress_;
        has_progress_ = false;
        b.done = seen == kDone;
        if (b.done) b.finish = finish_;
    }

private:
    void signal() {
        uint32_t v = word_.load(std::memory_order_relaxed);
        while (v != kDone && !word_.compare_exchange_weak(v, (v + 1) & 0x7FFFFFFFu, std::memory_order_release)) {
        }
#ifdef _WIN32
        WakeByAddressAll(&word_);
#else
        sys::wake_all(&word_);
#endif
    }

    std::mutex mu_;
    std::vector<int32_t> ids_;
    std::vector<TokenInfo> info_;
    Progress progress_;
    bool has_progress_ = false;
    Finish finish_;
    std::atomic<uint32_t> word_{0};   // 32 bits and lock-free: the size WaitOnAddress is given and a futex needs
    uint32_t seen_ = 0;   // connection thread only
};

}  // namespace fp4::server
