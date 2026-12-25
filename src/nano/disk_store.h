// disk_store.h - the conversation cache's disk store (lever 65, README "Conversations kept across a restart"): at a
// clean stop the engine writes the conversations its slots hold, one file each (tokens, cache rows, GDP states), and a
// later start reads one back into a slot when a request goes on from it further than from anything in memory. This file
// is the format and the file I/O; engine.cpp moves the pieces between the slots and the staging buffer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace fp4::nano {

// The file format's version; a file of another is deleted at open.
inline constexpr uint32_t kDiskVersion = 1;
// Cache rows (positions) per block, the unit of a sum: 5.9 MB with kv8 and the MTP head, 10.7 MB in bf16.
inline constexpr int kDiskRows = 1024;
// The files' extension. Not the Qwen server's: each server deletes what it cannot read in its folder, and both may be
// given the same one.
inline constexpr std::string_view kDiskExt = ".nnkv";

// The checksum of every piece of a file (and of the header): CRC32C in four interleaved lanes on the Arm CRC
// instructions, folded into 64 bits. Not a cryptographic hash: it finds a damaged or cut file. n: a multiple of 32.
uint64_t disk_sum(const void* p, size_t n);

// The identity of a model file: its name, size, the sum of its safetensors header and of four 64 KiB samples of its
// data (another file: of its first MiB). A copy in another folder has the same identity; the same tensors with other
// values do not. model_identity: a checkpoint folder's *.safetensors, params.json and tekken.json (the token ids).
std::string file_identity(const std::filesystem::path& file);
std::string model_identity(const std::filesystem::path& dir);

// The sizes of a file's pieces (multiples of 4 KiB): kDiskRows cache rows of every attention layer, one state.
struct DiskLayout {
    size_t block = 0;
    size_t state = 0;
};

// A stored resume point: the recurrent state after `pos` tokens. kind: the snapshot entry's (engine.cpp kPoint, kTail,
// kSys), or kDiskLive: the slot's own state at the end of its tokens.
inline constexpr int kDiskLive = 255;
struct DiskState {
    int pos = 0;
    int kind = 0;
    uint64_t sum = 0;
};

// What a file's header holds: the index entry of one stored conversation.
struct DiskConv {
    std::string name;                  // the file's name: 16 hex digits of the salt's and the tokens' hash, kDiskExt
    std::string salt;                  // its cache_salt
    std::vector<int32_t> tokens;       // the ids the slot was fed (a picture's rows by their keys)
    int prompt = 0;                    // how many of them its last request's prompt was
    uint64_t stamp = 0;                // larger: used more recently
    std::vector<uint64_t> block_sums;  // one per kDiskRows tokens begun
    std::vector<DiskState> states;     // by position; the live one last
    uint64_t bytes = 0;                // the file's size
    uint64_t head = 0;                 // the header's bytes: where the blocks start
    size_t blocks() const { return (tokens.size() + kDiskRows - 1) / kDiskRows; }
};

// The name a conversation is stored under (DiskConv::name).
std::string disk_name(std::string_view salt, std::span<const int32_t> tokens);

// How pieces get between the engine's memory and the staging buffer. Pieces 0 .. blocks() - 1 are the blocks, then the
// states in order. move starts one (at `host`), wait ends all started ones; false: *error says why.
struct DiskMover {
    std::function<bool(size_t piece, uint8_t* host, std::string* error)> move;
    std::function<bool(std::string* error)> wait;
};

class DiskStore {
public:
    // Opens `dir`, creating it readable by the current user only (Windows: a protected DACL with that user alone;
    // Linux: mode 0700), and reads every *.nnkv file's header (not its data). A file of another fingerprint, version
    // or layout, a short or damaged one, or one that cannot be read is deleted, as are leftovers of an interrupted
    // write. cap: the bytes the store may hold. Null and *error when the folder cannot be made or listed.
    static std::unique_ptr<DiskStore> open(const std::filesystem::path& dir, std::string fingerprint, const DiskLayout& layout,
                                           uint64_t cap, std::string* error);

    const std::vector<DiskConv>& convs() const { return convs_; }
    const DiskLayout& layout() const { return layout_; }
    uint64_t cap() const { return cap_; }
    // What open() found: kept files, deleted files and why (one line).
    const std::string& note() const { return note_; }

    // The file of a conversation in bytes (header included).
    uint64_t file_bytes(size_t tokens, size_t salt, size_t states) const;

    // Reads `pieces` of conversation c through `stage` (4 KiB aligned, at least the largest piece), checks each one's
    // sum and hands it to `to`. False and *error on a short or failed read or a wrong sum (the caller deletes the
    // file; pieces before the bad one may have been moved).
    bool read(size_t c, std::span<const size_t> pieces, std::span<uint8_t> stage, const DiskMover& to, std::string* error);

    // Writes one conversation: c gives name, salt, tokens, prompt, stamp and the states' pos and kind; `from` fills
    // the pieces. The sums and sizes are filled in. Written to <name>.tmp and renamed over <name>, so a stop cut
    // short leaves no damaged file under a stored name. The index (convs()) is not touched: the engine is stopping.
    bool write(DiskConv& c, std::span<uint8_t> stage, const DiskMover& from, std::string* error);

    // Deletes conversation c's file and forgets it.
    void remove(size_t c);
    // The newest stamp of any file (the stop numbers what it writes above it).
    uint64_t newest_stamp() const;

private:
    DiskStore() = default;
    bool read_header(const std::filesystem::path& p, DiskConv* c, std::string* why) const;
    uint64_t piece_at(const DiskConv& c, size_t piece) const;
    size_t piece_bytes(const DiskConv& c, size_t piece) const { return piece < c.blocks() ? layout_.block : layout_.state; }

    std::filesystem::path dir_;
    std::string fingerprint_;
    DiskLayout layout_;
    uint64_t cap_ = 0;
    std::vector<DiskConv> convs_;
    std::string note_;
};

}  // namespace fp4::nano
