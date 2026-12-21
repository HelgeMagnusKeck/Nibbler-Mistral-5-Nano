// paths.h - where the model files are: a models root (--models, or <exe dir>\..\models, the installed layout) or,
// without one, this machine's development folders. Header-only and standard library only, so nibbler.exe (also when
// it is built without the engine), nibbler-run.exe and the engine's defaults share it without linking a library.
#pragma once

#include <exception>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <system_error>

#include "src/model/devdirs.h"

namespace fp4::model {

// This machine's development folders (kDev*, NIBBLER_MODELS): src/model/devdirs.h.

// A models root: qwen4-nvfp4\ (the checkpoint), dflash2\ (the DFlash 2 drafter) and w4\dense-nvfp4.safetensors (our
// dense_w4 side file). The side file needs a folder of its own: the loader reads every *.safetensors of a folder.
inline constexpr const char* kRootModel = "qwen4-nvfp4";
inline constexpr const char* kRootDrafter = "dflash2";
inline constexpr const char* kRootW4Dir = "w4";
inline constexpr const char* kW4Name = "dense-nvfp4.safetensors";
// The checkpoint's shards are model-00001-of-NNNNN.safetensors .. model-NNNNN-of-NNNNN.safetensors: 4 in NVIDIA's,
// the one the installers put in place. NNNNN is read from the folder (the tests' references were made on an 11-shard
// copy with the same tensors); kShards only names the files when none is there.
inline constexpr int kShards = 4;

// NNNNN of the first model-00001-of-NNNNN.safetensors in dir; kShards when there is none.
inline int shard_count(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
#ifdef _WIN32
        const std::wstring n = it->path().filename().wstring();
#else
        // The name's bytes widened one to one: wstring() converts from UTF-8 on Linux and throws for a file name
        // that is not UTF-8. The shard names are ASCII, and no other name can match them this way.
        const std::string bytes = it->path().filename().string();
        const std::wstring n(bytes.begin(), bytes.end());
#endif
        constexpr std::wstring_view head = L"model-00001-of-", tail = L".safetensors";
        if (n.size() != head.size() + 5 + tail.size() || !n.starts_with(head) || !n.ends_with(tail)) continue;
        int k = 0;
        for (wchar_t c : n.substr(head.size(), 5)) {
            if (c < L'0' || c > L'9') { k = -1; break; }
            k = k * 10 + (c - L'0');
        }
        if (k > 0) return k;
    }
    return kShards;
}

// What the command line gave (empty: not given).
struct ModelFlags {
    std::string models, model_dir, drafter_dir, w4_file;
};

struct ModelPaths {
    std::string model_dir, drafter_dir, w4_file;
    std::string root;            // the models root the other paths come from; empty: the development folders
    bool root_found = false;     // root is <exe dir>\..\models (no --models)
    std::string exe_root;        // <exe dir>\..\models, for the messages
    bool model_flag = false, drafter_flag = false, w4_flag = false;   // given by --model-dir / --drafter-dir / --w4-file
};

// --models root first, then <exe_dir>\..\models if it is a folder, then the development folders; --model-dir,
// --drafter-dir and --w4-file override single paths.
inline ModelPaths find_models(const ModelFlags& f, const std::filesystem::path& exe_dir) {
    namespace fs = std::filesystem;
    ModelPaths p;
    try {   // path::string() throws for a folder name the ANSI code page cannot hold: then no root is found
        const fs::path beside = (exe_dir / ".." / "models").lexically_normal();   // (windows.h defines `near`)
        p.exe_root = beside.string();
        std::error_code ec;
        if (!f.models.empty()) p.root = fs::path(f.models).make_preferred().string();
        else if (!exe_dir.empty() && fs::is_directory(beside, ec)) p.root = p.exe_root, p.root_found = true;
    } catch (const std::exception&) {
        p.root.clear(), p.root_found = false;
    }
    // A release build has no development folders: the models folder next to the program is expected even when it is
    // not there, so the start error names it.
    if (!kDevFolders && p.root.empty() && !p.exe_root.empty()) p.root = p.exe_root, p.root_found = true;
    const fs::path r(p.root);
    const bool dev = p.root.empty();
    p.model_flag = !f.model_dir.empty(), p.drafter_flag = !f.drafter_dir.empty(), p.w4_flag = !f.w4_file.empty();
    p.model_dir = p.model_flag ? f.model_dir : dev ? dev_model_dir() : (r / kRootModel).string();
    p.drafter_dir = p.drafter_flag ? f.drafter_dir : dev ? dev_drafter_dir() : (r / kRootDrafter).string();
    p.w4_file = p.w4_flag ? f.w4_file : dev ? dev_w4_file() : (r / kRootW4Dir / kW4Name).string();
    return p;
}

// One line for the start log: where the model files come from.
inline std::string describe_models(const ModelPaths& p) {
    const std::string dev = dev_from_env() ? std::format("NIBBLER_MODELS {}", std::getenv("NIBBLER_MODELS"))
                                           : std::string("this machine's development folders");
    std::string s = p.root.empty()  ? std::format("{} (no {})", dev, p.exe_root)
                    : p.root_found ? std::format("{} (next to the program)", p.root)
                                   : std::format("{} (--models)", p.root);
    if (p.model_flag) s += ", checkpoint " + p.model_dir + " (--model-dir)";
    if (p.drafter_flag) s += ", drafter " + p.drafter_dir + " (--drafter-dir)";
    if (p.w4_flag) s += ", side file " + p.w4_file + " (--w4-file)";
    return s;
}

// The first file a start needs that is not there, as a message for the person starting the program ("" when all are
// there): always the tokenizer's two files; with weights also config.json and every shard, and with drafter the
// drafter's two files. The dense_w4 side file is not checked: without it the engine runs, slower (core.cpp w4_open).
inline std::string missing_model_file(const ModelPaths& p, bool weights, bool drafter) {
    namespace fs = std::filesystem;
    auto where = [&](bool flag, const char* flag_name) -> std::string {
        if (flag) return std::format("  The folder was given with {}.\n", flag_name);
        if (p.root_found) return std::format("  It belongs in the models folder next to the program, {}.\n", p.root);
        if (!p.root.empty()) return std::format("  It belongs in the models folder given with --models, {}.\n", p.root);
        return std::format("  There is no models folder next to the program ({}), so this machine's development folder "
                           "was tried.\n", p.exe_root);
    };
    auto check = [&](const std::string& dir, std::string_view name, const char* what, const char* holds, bool flag,
                     const char* flag_name) -> std::string {
        std::error_code ec;
        const fs::path d = fs::path(dir).make_preferred();
        const bool no_dir = !fs::is_directory(d, ec);
        if (!no_dir && fs::is_regular_file(d / name, ec)) return {};
        std::string s = no_dir ? std::format("the {} folder is missing: {}\n", what, d.string())
                               : std::format("a model file is missing: {}\n", (d / name).string());
        s += std::format("  The {} folder {} must hold {}.\n", what, d.string(), holds);
        s += where(flag, flag_name);
        s += "  Run the Nibbler installer again to put the model files in place, or start the program with --models "
             "<folder>, the folder that holds qwen4-nvfp4\\, dflash2\\ and w4\\.\n";
        return s;
    };
    const int shards = shard_count(fs::path(p.model_dir).make_preferred());
    const std::string main_holds = std::format("config.json, tiktoken.model, tokenizer_config.json and the {0} files "
                                               "model-00001-of-{0:05}.safetensors .. model-{0:05}-of-{0:05}.safetensors",
                                               shards);
    const char* kMainHolds = main_holds.c_str();
    static constexpr const char* kDrafterHolds = "config.json and model.safetensors";
    for (const char* name : {"tiktoken.model", "tokenizer_config.json"})
        if (auto s = check(p.model_dir, name, "checkpoint", kMainHolds, p.model_flag, "--model-dir"); !s.empty()) return s;
    if (!weights) return {};
    if (auto s = check(p.model_dir, "config.json", "checkpoint", kMainHolds, p.model_flag, "--model-dir"); !s.empty())
        return s;
    for (int k = 1; k <= shards; ++k) {
        const std::string name = std::format("model-{:05}-of-{:05}.safetensors", k, shards);
        if (auto s = check(p.model_dir, name, "checkpoint", kMainHolds, p.model_flag, "--model-dir"); !s.empty()) return s;
    }
    if (drafter)
        for (const char* name : {"config.json", "model.safetensors"})
            if (auto s = check(p.drafter_dir, name, "drafter", kDrafterHolds, p.drafter_flag, "--drafter-dir"); !s.empty())
                return s;
    return {};
}

}  // namespace fp4::model
