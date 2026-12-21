# Contributing to Nibbler

Thank you for wanting to help. Nibbler does one thing: it runs Qwen4-35B-A3B in NVIDIA's NVFP4 format as fast as
the memory of one chip allows. The chip is the NVIDIA N1X / GB10 (Blackwell, sm_121a), in the RTX Spark laptops under
Windows 11 on Arm and in the DGX Spark under DGX OS. Most of these rules follow from that.

## Before you start

- **Bug fixes:** open a pull request straight away, or an issue first if you are not sure it is a bug.
- **Anything bigger** (a speedup, a feature, a new option): open an issue first and say what you want to change and
  how you will measure it. Many ideas have already been measured, and some were dropped: the reasons are in
  [BENCHMARKS.md](BENCHMARKS.md) and the READMEs of the components in `src/`. Agreeing
  on the approach first saves you work.
- **Questions:** open an issue.

## Branches

- **Pull requests go against `development`**, never `main`.
- `main` holds what has been released. The owner merges `development` into `main` and makes the releases;
  pre-releases come from `development`.
- Pull requests are squash-merged: one pull request becomes one commit, with you as its author.

## What fits Nibbler

- **One model, one chip.** CUDA arch `sm_121a`, nothing else: no fallbacks, no portability layers, no "if the GPU
  supports" branches. Windows (MSVC Arm64, CUDA 13.5) and Linux (GCC 14, CUDA 13.0) are the two builds of the same
  chip. Platform code is an `#ifdef _WIN32` / `#else` pair, or a `<name>_linux.cpp` file beside the Windows one.
- **Our own C++ and CUDA.** No Python in the server (Python is fine in `tools/` and `tests/`). Code by others only
  where its license lets Nibbler stay MIT and a measurement shows it pays for itself, including what it adds to the
  download; every such library is listed in [third_party/README.md](third_party/README.md). No CUDA library DLLs.
- **Other engines are read, never copied.** llama.cpp, other engines and the transformers model code may show how
  something works: describe it in your own words and write your own code.
- **One copy of every weight** in memory.

## What a pull request needs

1. **One change.** A speedup and a refactor are two pull requests.
2. **Numbers for every speed claim**, measured on an RTX Spark or a DGX Spark. Name the machine, its memory and GPU
   share, the driver, the commit before and after, and the command or tool (the Nibbler App's benchmark,
   `tools/appbench.py`, `tools/prosebench.py`). The speed drifts about 10 % between GPU sessions, so compare the two
   builds in alternating runs in one session (A B B A). A speedup without numbers is not merged.
3. **The output stays the same**, shown by the tests in `tests/` for the parts you touched (the golden and identity
   tests compare against stored outputs). If your change is meant to change the output (a different number format,
   say), say so and show its cost in quality: the mean KL divergence against the BF16 model (`tools/kld`), or at least
   the quality set.
4. **Both builds.** Say which system you built and tested on (`build.cmd` on Windows, `build.sh` on Linux). A change
   to platform code must build on both; if you could only test one, say so and the owner tests the other.
5. **Tests stay short:** a test is a program that prints what it checked and exits 0 or 1, in about a minute at most.
   New behaviour gets a test.
6. **Docs:** update the README of the component you changed, and [BENCHMARKS.md](BENCHMARKS.md) when numbers change.
7. **Nothing private or large:** no model files, no binaries, no paths or names from your machine.

The pull request template lists these as a checklist.

## Code

- Host code C++23, CUDA code C++20. Warnings are errors on Windows (`/W4 /WX`); keep the Linux build (`-Wall
  -Wextra`) free of warnings too.
- Namespace `fp4`. No exceptions across component borders, no RTTI, no iostreams in the server.
- Fast by construction: know what every hot loop costs, and allocate nothing in a hot path. A trick without a
  measurement is not kept.
- Comments say why, not what. Every file starts with two or three lines on what it is for.
- A component is a folder under `src/` with a `CMakeLists.txt` that only defines its targets; the root sets the flags.

## License and sign-off

Nibbler is MIT-licensed, and so is your contribution. Sign off each commit to confirm the
[Developer Certificate of Origin](https://developercertificate.org/), that you have the right to contribute the code
under this license:

```
git commit -s
```

This adds a `Signed-off-by: Your Name <your address>` line. A GitHub noreply address is fine.

Code written with an AI assistant is welcome, as long as you have read it, tested it and stand behind it like your own.

## Security

Please don't describe a security problem in a public issue. Open an issue that asks for a private contact, without
details, and the owner will get back to you.

## After you open a pull request

The owner reviews it, may ask for changes or more measurements, and merges it into `development`. It ships in the
next release.
