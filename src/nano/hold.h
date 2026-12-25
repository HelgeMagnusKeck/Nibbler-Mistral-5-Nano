// hold.h - weights that outlive the engine's process, for development on slow disks (Linux): nano_hold loads one group of
// a plan's regions into exportable GPU memory (cuMemCreate) and keeps it; an engine, test or tool started with
//   NIBBLER_NANO_HOLD=<socket>[,<socket>]
// maps the same memory instead of reading the disk (weights.cpp: make_plan attaches, load() skips what is held). The
// same bytes at the same speed; one copy of them. Groups: "experts" (the hVQ region) and "trunk" (every other weight).
// A block says what it was made for (key); a plan that needs something else is refused, not loaded half.
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "src/gpu/result.h"

namespace fp4::nano::hold {

class Block {
public:
    ~Block();
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;
    static Result<std::unique_ptr<Block>> create(size_t bytes, std::string key);   // the holder
    static Result<std::unique_ptr<Block>> attach(const std::string& socket);       // the user
    // The holder: gives the block to everyone who connects, until SIGTERM / SIGINT.
    Result<void> serve(const std::string& socket) const;
    void* base() const noexcept { return base_; }
    size_t bytes() const noexcept { return bytes_; }
    const std::string& key() const noexcept { return key_; }

private:
    Block() = default;
    Result<void> map();
    void* base_ = nullptr;
    size_t bytes_ = 0;
    unsigned long long handle_ = 0;
    std::string key_;
};

}  // namespace fp4::nano::hold
