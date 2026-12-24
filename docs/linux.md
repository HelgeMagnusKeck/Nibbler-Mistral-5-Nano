# Nibbler on Linux (NVIDIA DGX Spark)

The Linux version is the same server for the NVIDIA DGX Spark: the GB10 chip has the GPU and the cores of the N1X
laptops Nibbler was written for, and DGX OS (Ubuntu 24.04, aarch64) in place of Windows. The kernels, the model code,
the APIs and the settings are the same; only the calls into the system differ.

**Status.** There is no DGX Spark where Nibbler is developed. The Linux version is built and tested in WSL 2 on the
Windows laptop, whose GPU CUDA sees from Linux. One DGX Spark has run it so far, in a user's report
([issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6)): server 0.4.5 with the installer's defaults started,
passed every check of `spark-check.py` and wrote C++ at 176 tok/s, one run (see
[The first run on a DGX Spark](#the-first-run-on-a-dgx-spark)). The 0.4.7 package, as downloaded, ran on a GB10 with
the stock driver 580.142: every check passed, C++ at 196 tok/s, reads of 32K tokens at 6,364 tok/s, 8 coding agents to
240K tokens with only `promptSliceMs` 600 set as fast as with a hand-sized cache (same issue). The other numbers in the README are the laptop's,
under Windows. If you have a DGX Spark:
[Testing Nibbler on a DGX Spark](linux-spark-tests.md) takes you through a first run and says what to send back.

Text and pictures work as on Windows (the same answers, bit for bit, in WSL); video does with FFmpeg (see
[Video](#video)).

## Requirements

- **An NVIDIA DGX Spark** (GB10: compute capability 12.1, aarch64) with **DGX OS 7** (Ubuntu 24.04). `nvidia-smi`
  must work and name a GPU with compute capability 12.1.
- **NVIDIA driver 580 or newer (CUDA 13.0): stock DGX OS 7 is enough.** Since 0.4.6 the program is built with
  CUDA 13.0, which DGX OS 7's driver 580 runs, so there is no driver to upgrade by hand. A newer driver runs it too
  (a driver runs programs built for its CUDA version and older ones). The server does not start when the driver
  supports an older CUDA than the build's, and the installer stops then (`--force` installs anyway). `nvidia-smi`
  shows the driver and its CUDA version. 0.4.5 was built with CUDA 13.5 and needed driver R620 (see
  [The first run on a DGX Spark](#the-first-run-on-a-dgx-spark)).
- **128 GB of memory.** Linux and the GPU take their memory from the same 128 GB, so there is no GPU memory share to
  set, as there is on Windows. The memory must be free when the server starts: `start-nibbler.sh --plan` prints
  what a start would take and whether it fits now.
- **50 GB of free disk space**, and the internet for the 45 GB model download.
- **bash, curl, sha256sum, python3** (standard library only), **ss** and **systemd**: all part of DGX OS. Nothing is
  installed system-wide, the install needs no `sudo`, and there is no Docker image. A minimal container may lack `ss`
  (`sudo apt install iproute2`): the start and stop scripts find the running server with it.
- The program needs glibc and the system's `libcurl.so.4` (package `libcurl4t64`, which `curl` brings), and the
  driver's `libcuda.so.1`. The C++ runtime and CUDA's own runtime are linked in.

## Install

Download `Nibbler-<version>-linux-arm64.tar.gz` from the
[releases](https://github.com/HelgeMagnusKeck/Nibbler/releases), then:

```bash
tar -xzf Nibbler-<version>-linux-arm64.tar.gz
cd Nibbler-<version>-linux-arm64
./install.sh
```

`install.sh` installs for the current user, into `~/.local/share/nibbler` (or `$XDG_DATA_HOME/nibbler`):

- It checks the machine first and says how to fix what is missing: aarch64, the GPU and its driver (`nvidia-smi`),
  the C library the program was built for, its shared libraries, the memory, the disk space. Nothing is written
  before the checks pass (`--force` goes on anyway). Memory that is taken by other programs right now is a warning,
  not a stop.
- It copies the program: `bin/nibbler`, `start-nibbler.sh`, `stop-nibbler.sh`, `uninstall.sh`, `models.json`, the
  licenses, and writes `settings.json`.
- It downloads the model files of `models.json` from Hugging Face with `curl`, at the exact versions Nibbler was
  tested with, into `models/`, and checks every file's size and SHA-256. A download that stops goes on where it
  stopped when the installer runs again. The files and the two checkpoints offered are the ones the Windows
  installer takes ([README, The model files](../README.md#the-model-files)).
- It writes a systemd user service, `~/.config/systemd/user/nibbler.service`, and asks whether to enable it.
- At the end the installed program says what a start with the settings takes (`nibbler --plan`).

Running it again repairs or updates the installation; model files that are already right are kept, and not hashed
again (`--verify` hashes them again).

| Option | What it does |
| --- | --- |
| `--target <folder>` | install somewhere else |
| `--source <folder>` | take the model files from a folder instead of downloading them. They are found by file name, in subfolders and behind symbolic links (a Hugging Face cache), and checked by SHA-256; what the folder lacks is downloaded. `--link` makes hard links instead of copies when the folder is on the same file system |
| `--model-dir <folder>` | keep the checkpoint (43.7 GB of the 45) in a folder of your own. Files it holds are checked and used where they are, nothing is copied; missing ones are downloaded into it; a copy in the install folder is removed. Nothing else in the folder is deleted, and a folder with other `*.safetensors` files is refused, because the server would load them too. Kept in `settings.json` (`"modelDir"`). `--no-model-dir` goes back to the install folder |
| `--no-w4`, `--w4` | without the dense W4 side file (`models/w4/dense-nvfp4.safetensors`, 0.8 GB): it is not downloaded, `settings.json` says `"w4": false`, and the server starts with `--no-w4` (the dense matrices in 8-bit from the checkpoint; on the laptop writing was 13-20 % faster with the file, 2026-12-09). A side file already there stays where it is. `--w4` turns it on again and downloads it if it is missing or wrong (`"w4": true`). Without either the setting is kept (absent: on); an interactive install asks once while it is not set and the file is not there |
| `--port <n>` | the server's port, kept in `settings.json` |
| `--autostart`, `--no-autostart` | enable or disable the service without being asked |
| `--unattended` | ask nothing, take the defaults |
| `--verify` | hash every model file again |
| `--force` | install even when a check fails |

`NIBBLER_HF_BASE` names another host than `https://huggingface.co` for the downloads (the tests use it).

## Use

```bash
~/.local/share/nibbler/start-nibbler.sh             # in this terminal; Ctrl+C stops it
~/.local/share/nibbler/start-nibbler.sh --service   # in the background, as the systemd user service
~/.local/share/nibbler/stop-nibbler.sh              # stops either; --force also when requests are running
~/.local/share/nibbler/start-nibbler.sh --plan      # what a start would take; starts nothing
```

The server listens on `http://127.0.0.1:8085`: the APIs, the model id and the dashboard are those of the
[README](../README.md#api-compatibility).

**Reaching it from other machines.** With `listen` set to `0.0.0.0` (or `::`), `start-nibbler.sh` (in a terminal at
the start, with `--service` once the server answers) and the installer's last lines print, besides
`Dashboard: http://127.0.0.1:8085/`, the address other machines use: `From other machines: http://<address>:8085/`,
the first IPv4 address of `hostname -I`. It is an address, not the host name: without an API key the server answers
IP addresses and `localhost`, and host names only when `allowedHosts` lists them. When `apiKey` is empty they also
print `No API key is set: anyone on your network can use this server. Set "apiKey" in settings.json.` With one
specific address in `listen` (say `10.0.0.20`), the server answers only there: `--service` waits for it at that
address, and the dashboard line names it.

**Settings** are in `settings.json` in the install folder, with the same keys as on Windows: `port`, `ctx`, `slots`,
`listen` (`0.0.0.0` for the local network, then also set `apiKey`), `apiKey`, and the optional ones the comment at
the top of `start-nibbler.sh` lists. `start-nibbler.sh` turns them into the server's options exactly as
`start-nibbler.ps1` does; `start-nibbler.sh --print-only` shows the command line. Options for `nibbler` itself can
follow `--`: `start-nibbler.sh -- --kv8`. Settings apply at the next start.

**The service.** `start-nibbler.sh --service` runs `systemctl --user start nibbler.service` and waits until the
server answers. The service starts `start-nibbler.sh`, which reads `settings.json` and replaces itself with
`bin/nibbler`. Its output is in the journal: `journalctl --user -u nibbler.service -f`. After a crash systemd starts
it again; after an error at start (a missing model file, too little memory, the port in use) it does not. The
installer writes the file again each time it runs, so changes of your own belong in a drop-in
(`systemctl --user edit nibbler.service`): environment variables such as `NIBBLER_PROMPT_K8`, a proxy, or a `PATH`
with FFmpeg.

**Start by itself.** Enabled (`install.sh --autostart`, or "yes" when the installer asks), the service starts with
your user session, at login. A user's services stop when the user's last session ends, an SSH session too. On a
machine nobody logs in to, lingering makes systemd start your services when the machine starts and keep them
running after you log out: `sudo loginctl enable-linger $USER`. The installer says so and does not change that
setting.

**Stopping.** `nibbler` stops cleanly on SIGINT (Ctrl+C), SIGTERM (`stop-nibbler.sh`, `systemctl --user stop`) and
SIGHUP (the terminal went away): it ends the running requests and exits with 0. `stop-nibbler.sh` leaves a server
that is working on requests unless `--force` is given, sends SIGTERM, and kills the process if it has not ended after
15 s. Then it waits until the memory the server held is free again, 60 s at most (`--mem-wait <seconds>`, `0`: not at
all), and says how long that took: in another engine's two-Spark setup (with Docker) the memory took 30-60 s to come
back after a server ended, and a start before that would plan with less. It waits for what `nibbler --plan` counts
for a running server: the device block and the pinned memory the server names in `/health`, and the rest of its own
RAM; 9 parts in 10 of it back count as free, since other programs move the figure too. Exit code 1 is an error at
start, 2 a wrong option.

**Uninstall.** `~/.local/share/nibbler/uninstall.sh` stops the server, removes the service and the program, and asks
whether to keep the model files (kept by default; `--remove-models`, `--keep-models`). A model folder of your own is
never touched.

## Many agents, long contexts

Several coding agents at once whose conversations grow long (a DGX Spark owner runs 8 agents to ~240K tokens each,
[issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6)) need three things: room for every conversation in the
conversation cache, resume points for every conversation, and reads that do not wait too long behind the writers.
The settings.json keys (all optional; `start-nibbler.sh` and `start-nibbler.ps1` turn them into the options):

| Key | Option | What it does | For 8 agents to 256K |
| --- | --- | --- | --- |
| `kv8` | `--kv8` | the cache as 8-bit codes: twice the tokens in the same memory, reads a little faster | `true` |
| `kvGib` | `--kv-gib G` | the cache's size; absent: auto. On Linux, since 0.4.7, auto takes every slot's whole context and a quarter more (at most 64 GiB, keeping 10 GiB free for other programs): 8 x 256K with kv8 29 GiB, 2.67M tokens (before: 16 GiB, 1.47M) | absent, or 32 |
| `snapshots` | `--snapshots N` | resume points (74.4 MiB of memory each, up to 4 per conversation); a full pool drops whole idle conversations, whose next turn reads everything again. Absent: auto; since 0.4.7 8 per slot when the cache is larger than 4 GiB (at least 64, at most 128), half as many again with `snapStride` (8 slots: 96) | absent, or 96 |
| `snapStride` | `--snap-stride N` | long reads also keep a snapshot every N tokens and where a prompt leaves the cached part; since 2026-12-20 on by default at 8192 (0 off) | 32768 |
| `promptSliceMs` | `--prompt-slice-ms N` | while others write, a prompt read goes on for up to N ms between two of their rounds (0, the default: a 20th of a prompt chunk per round) | 600 |
| `ctx`, `slots` | `--ctx`, `--slots` | context per conversation, requests at once | 262144, 8 |

```json
{ "ctx": 262144, "slots": 8, "kv8": true, "snapStride": 32768, "promptSliceMs": 600 }
```

`start-nibbler.sh --plan` shows what the cache and the snapshot pool come to. `/metrics` (`engine.cache`) counts the
cache's hits, the tokens it saved, evictions and the snapshots in use: evictions that climb mean the cache or the
snapshot pool is too small. `tools/agentsbench.py` (in the repository) runs N synthetic agents against a server and
reports the whole run, the time to the first token (mean, p50, p90), the turn time, tokens per second and the cache's
share of the prompts.

**What `promptSliceMs` does.** Prompt reads run one at a time. While others write, the reading request gets one
part of its prompt chunk per decode round, a little more than half of the GPU, so the reads of the other agents queue
behind it. With 600 ms it reads for up to 0.6 s between two rounds: reads finish sooner, the writers write more slowly
meanwhile. The owner's runs (8 agents to 240K, 32 GiB kv8 cache): the first token 36.4 s -> 11.0 s (150) -> 6.8 s
(600), a turn 62 -> 47 s, the whole run 8.7 -> 8.0 min; short prompts 503 -> 483 tok/s with 8 at once. On the laptop
(8 agents to 96K, ~12K tokens per turn, 2026-12-20, src/engine/README.md "Many readers behind writers"): the first
token 18.5 s -> 9.2 s (150) -> 4.0 s (600), a turn 25 -> 21 s, the whole run 195-224 s -> 171-189 s; 8 short
prompts at once 550-559 -> 535-580 tok/s, within the runs' spread. It stays off by default because a single writer beside a
long read suffers: beside a 64K-token read its stream slowed from 28-51 to 4-7 chunks a second, with 0.7 s pauses. Use
it for agents, which wait for whole answers, not for a chat that streams while long documents are read.

**Snapshots and the cache.** In the owner's runs the defaults (a set `--kv-gib 32`, so 32 snapshots, no
`--snap-stride`, which was off by default until 2026-12-20) took 34 min with a median first token of 119 s; `--snap-stride 32768` with 96 snapshots 8.7 min. On
the laptop's smaller run nothing was evicted with 32 snapshots or with 96 (8 agents on 8 slots keep 32-35). With 12
agents on 8 slots (to 64K, ~12K tokens per turn) 32 snapshots evicted whole conversations 29 times: 386-407 s, first
token 61-64 s on average, 33 % of the prompt tokens cached; 64 snapshots evicted none: 194 s, 29 s, 71 %. The new
auto sizes give 64 snapshots for 8 slots, 96 with `snapStride`, and, on Linux, a cache that holds every slot's
whole context, without setting `kvGib` or `snapshots`.

## Start time and pinned memory

A start pins about 25 GiB of host memory that the GPU reads: the n-gram table and the embedding (20.3 GiB), the
snapshot pool and the loader's buffers. In 0.4.6 and older each piece is one `cudaHostAlloc`, which pins at about
3 GiB/s on a DGX Spark ([issue #7](https://github.com/HelgeMagnusKeck/Nibbler/issues/7): 6.5 s of a 9.9 s load)
and at 0.75-2.9 GiB/s under WSL, one thread zeroing and pinning page by page. Since 0.4.7 the Linux version maps the
memory, lets up to 16 threads fault its pages in, and pins it with one `cudaHostRegister`. Under WSL that pins
20 GiB in 1.7-1.9 s instead of 7.0-10.0 s (A B B A, [lab/pin](../lab/pin/pin.cu)), and the GPU reads the memory
as fast as before. Windows keeps `cudaHostAlloc`.

The start log says how it went:

- `load pinning:` how the memory was pinned and how long it took;
- `start steps (s):` the engine's start by step, in seconds each: `gpu` (CUDA and the kernels' own set-up), `plan`
  (the file headers, the `dense_w4` side file's hash, the memory plan), `arena` (the device block), `load`,
  `buffers`, `re-layout` (the experts), `stage 2` (conversions after the load), `slots`, `graphs` (CUDA graphs);
- `load steps (s since the load began):` the load by step, `mapped regions` being the pinning;
- `nibbler: start`, just before `nibbler: engine`: the whole start from the process's first instruction, in parts
  (finding the model files, the tokenizer and the GPU, the vision tower, the engine, opening the port).

Four environment variables change the pinning, for timing it on a DGX Spark. They are read at the start, so with
`start-nibbler.sh` in a terminal they go before it (`NIBBLER_PIN_MODE=alloc ~/.local/share/nibbler/start-nibbler.sh`;
for the service, in a drop-in, see [Use](#use)):

| Variable | Default | What it does |
| --- | --- | --- |
| `NIBBLER_PIN_MODE` | `register` | `alloc`: one `cudaHostAlloc` per piece, as in 0.4.6 and older. On a GB10 (issue #6, one start each) the two were alike: register 4.96 s, alloc 4.31 s |
| `NIBBLER_PIN_THREADS` | 16 (fewer with fewer CPUs) | the threads that fault the pages in, 1 to 256 |
| `NIBBLER_PIN_HUGE` | `0` | `1`: asks for transparent huge pages (`MADV_HUGEPAGE`). Under WSL 1.0-1.2 s for 20 GiB instead of 1.7-2.5 s. Off by default: with memory full of the page cache (after copying the model files, say) the kernel may compact memory to make huge pages, which nobody has timed. On a GB10 (issue #6, one start each): 53 s instead of 5.0 s. Leave it off |
| `NIBBLER_PIN_OVERLAP` | `1` (since 0.4.8) | `1`: pins on a helper thread while the loader reads the weights that go to the GPU's block; the blocks of the n-gram table and the embedding wait for it. Only the faulting-in overlaps: the `cudaHostRegister` call stops the process's other CUDA calls while it runs (lab/pin). On a GB10 with the model on a SATA disk (~1 GB/s; issue #6, two starts each) the pinning (4.3-5.8 s) hid behind the reads: start 49.7-49.8 s against 52.6-53.7 s with `0`. At worst, with reads faster than the pinning, it is as slow as pinning first. `0`: pinning first, as in 0.4.7 |

`NIBBLER_TABLES_GPU=1` (`--tables-gpu`) puts the n-gram table and the embedding into the GPU's block instead
(`cudaMalloc`), so they need no pinning at all. On a DGX Spark both come out of the same memory; whether that starts
faster, and how it changes the speed, has not been measured there.

## Video

Video, and pictures in other formats than JPEG, PNG, BMP and GIF, need FFmpeg (`ffmpeg` and `ffprobe`) on the
server's `PATH`. It is optional and not part of Nibbler: the server runs it as a separate program when it finds it.
The installer neither checks for it nor installs it.

- Ubuntu's FFmpeg 6.1 (`sudo apt install ffmpeg`) works. Its conversion of video frames to RGB differs by up to 3
  levels from FFmpeg 8.1's, which the Windows server and the test references use.
- For the same frames as on Windows, build FFmpeg 8.1.x from source
  (`./configure --disable-autodetect --disable-doc --disable-ffplay --enable-zlib`: static, LGPL) and put its `bin`
  folder first on the server's `PATH`.
- The service does not see the `PATH` of your shell: for a folder outside the system's, add
  `Environment=PATH=<folder>:/usr/local/bin:/usr/bin:/bin` in a drop-in (`systemctl --user edit nibbler.service`).

## Build from source

On the DGX Spark, or any aarch64 Ubuntu 24.04 with the GPU:

```bash
# the toolchain: GCC 14, CMake, Ninja, libcurl's headers
sudo apt install g++-14 cmake ninja-build libcurl4-openssl-dev
# CUDA 13.0: the compiler and the headers only, from NVIDIA's apt repository
#   https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa
sudo apt install cuda-minimal-build-13-0 cuda-cccl-13-0

bash build.sh main all                               # everything; binaries in build/main/bin
bash build.sh text src/text+tests/text               # some components: binaries in build/text/bin
```

`build.sh <build name> [components] [targets]` is the twin of `build.cmd`: a build name of your own, component
folders joined with `+` (or `all`), then Ninja targets. It takes CUDA from `/usr/local/cuda-13.0` (`CUDA_DIR` names
another folder) and compiles with `g++-14` (`NIBBLER_CXX`). `NIBBLER_CMAKE_ARGS` adds cmake options.

**CUDA 13.0.** The Linux build uses CUDA 13.0 (the Windows build 13.5), so that a release runs on DGX OS 7's stock
driver 580: a program needs a driver for its CUDA version or a newer one. `package.sh` writes the build's CUDA version
into `package.json`, and the installer checks the driver against it. 13.0's `ptxas` has a bug 13.5's does not: it
assembles `cp.async` with an L2 cache hint (`.L2::cache_hint`) into a copy instruction (LDGSTS) that reads uniform
registers nothing has written, and the hyper-connection chunk kernels stop with an illegal instruction. Below CUDA
13.5 those copies go without the hint (`FP4_HC_CP_ASYNC_HINT` in `src/kern/hc/device.cuh`, used there and in
`src/kern/hc/chunk.cu`); the hint only steers the L2 cache, so the results are the same bits. Every Linux test passes
with 13.0 with output equal to a 13.5 build's, and the server's speed measured the same (WSL, A B B A runs). To build
with 13.5 instead (its program then needs driver R620 or newer):

```bash
CUDA_DIR=/usr/local/cuda-13.5 bash build.sh main all
```

**GPU programs run one at a time**, through `tools/gpu.sh [-t seconds] <program> [arguments]`, the twin of
`gpu.ps1`: a lock and a time limit.

**Model files for development:** `NIBBLER_MODELS` names a models folder (`qwen4-nvfp4/`, `dflash2/`, `w4/`), such as
an installation's `~/.local/share/nibbler/models`; `NIBBLER_MODEL_DIR` names a checkpoint folder that is elsewhere.
A build is started directly: `build/main/bin/nibbler --models <folder> --port 8085`.

**The installer's test** needs no GPU and no network: `bash tests/installer/linux/install_tests.sh`.

**The release package:**

```bash
tools/release/build-release.sh      # the build "relbuild": NIBBLER_RELEASE, no private strings
tools/release/package.sh            # <build root>/release/Nibbler-<version>-linux-arm64.tar.gz and SHA256SUMS
```

`package.sh` takes the version from `src/server/server.h` and the tokenizer for its smoke test from
`NIBBLER_MODEL_DIR` or `NIBBLER_MODELS` (`--tokenizer-dir`). It refuses to make the archive when:
- the program needs a shared library other than glibc's, `libcurl.so.4` and the driver's `libcuda.so.1`, or has a
  library search path of its own;
- the program or a text file holds a private string (the user names, the home folder, the host name, git's e-mail
  address and its domain, the machine's network addresses, all taken from the machine when the script runs);
- the packaged program with `--fake` does not answer `/health`, or does not end with exit code 0 on SIGTERM.

## Developing on the Windows laptop: WSL 2

The laptop's GPU is the DGX Spark's, and WSL 2 shows it to CUDA under Linux. So the Linux version is built and tested
there, in Ubuntu 24.04 (arm64), from the same work tree as the Windows build.

- **Packages:** the same as above. No NVIDIA driver package is installed in WSL: the driver is the Windows one, and
  WSL provides its `libcuda.so.1` and `nvidia-smi`.
- **Building:** `build.sh` in a work tree on a Windows drive (`/mnt/c/...`) puts its builds in
  `~/nibbler-build/<work tree's folder name>/<build name>`, because compiling into a Windows drive from WSL is
  several times slower. From PowerShell:

  ```powershell
  wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/<work tree>/build.sh <name> <components> [targets]
  ```
- **GPU programs:** Windows programs and WSL programs share the GPU, so the Windows lock is taken together with the
  Linux one. From the work tree, in PowerShell:

  ```powershell
  pwsh -File tools\gpu.ps1 -TimeoutSec 120 tools\wslgpu.cmd [env NAME=value ...] <linux program> [args]
  ```

  `wslgpu.cmd` runs `tools/gpu.sh -t 110` inside WSL; `NIBBLER_GPU_SEC` on the Windows side sets another limit.
- **Model files** are copied onto WSL's own disk (`~/models`), and the tests read them there: through `/mnt/<drive>`
  a load runs at 0.22 GB/s (the Qwen checkpoint in 210 s), from WSL's ext4 in 5.5 s (8 GB/s). The copy goes as a
  tar stream through `wsl.exe` (536 MB/s; `cp` through `/mnt` manages 95). Point `--models` at the
  copies.
- **Memory:** WSL has only the memory Windows gives it (30 GB on the laptop), and CUDA under WSL does not see what
  the Windows programs use of the GPU share. The installer's memory check fails there: `install.sh --min-ram-gb 1`
  or `--force` for a test installation.
- **Line ends and modes:** `.gitattributes` gives every text file LF. Git on Windows cannot set the executable bit
  by itself: new scripts need `git update-index --chmod=+x <file>`.

## The first run on a DGX Spark

Everything above was built and tested in WSL on the laptop. What only a real DGX Spark can show, and what to look at
the first time, with what the first report says.

**The first report** ([issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6), one run): a Dell GB10 with
DGX OS 7.5.0 (kernel 7.0.0-1027-nvidia, MemTotal 121.6 GiB, CmaTotal 0). The driver was updated by hand to
620.73.04 with CUDA 13.5 from NVIDIA's CUDA apt repository (`nvidia-driver-620-open`, `cuda-toolkit-13-5`), since
the DGX Dashboard did not offer them; Secure Boot had to be off for the driver to load. Server 0.4.5 with the
installer's defaults (8 slots, 196,608 tokens of context):

- the start said `unified memory`; no CMA limit; the `O_DIRECT` reads went straight into pinned memory, with no
  bounce buffer;
- the plan: a 40.24 GiB device block and 25.07 GiB pinned, of 116 GiB free;
- load 14.3 s, start-up 17.8 s;
- `spark-check.py`: all 8 checks passed. Writing C++ (1,024 tokens) 176.0 tok/s with 51 % of the drafts taken;
  reading 4K 5,760 and 32K 5,846 tok/s; four requests at once 375 tok/s in all; pictures work;
- Ctrl+C stopped the server cleanly (`nibbler: stopping`); `start-nibbler.sh --service` said it was ready after
  18 s, and `stop-nibbler.sh` stopped it, with 118.0 of 122 GB available afterwards;
- with `listen` set to `0.0.0.0` the 0.4.5 script still printed only `Dashboard: http://127.0.0.1:8085/`. It now
  also prints the address for other machines (see [Use](#use)).

**Before the driver update** the machine was as it came: DGX OS 7.5.0 (build 2026-03-23), kernel 7.0.0-1025-nvidia,
driver 580.178.04 with CUDA 13.0, MemTotal 127,533,140 kB, CmaTotal 0. The DGX Dashboard lags behind the driver
versions NVIDIA supports, so it offered nothing newer. The 0.4.5 installer only warned (`[warn] NVIDIA driver:
580.178.04, CUDA 13.0, older than the CUDA 13.5 Nibbler is built with`, with `sudo apt update && sudo apt
full-upgrade` as the fix), and its last check said `[ok] nibbler --plan: the server would start`. The server then
refused to start, with the message written for Windows ("Update the NVIDIA driver to 616.41 or later ...
NVIDIA app > Drivers") inside "the vision tower did not start", and the hint to start with `--no-vision`, which
would have failed the same way. Since then (0.4.6): the Linux version is built with CUDA 13.0, which the stock driver
580 runs; on a driver for an older CUDA than the build's the installer fails the driver check and names the driver to
install; `--plan` checks the driver too (without opening a CUDA context) and says the server would not start; and the
server checks the GPU before the vision tower, so the message reads, for example, `nibbler: the NVIDIA driver is too
old: it supports CUDA 12.9, this build needs CUDA 13.0. Install an NVIDIA driver for CUDA 13.0 or newer ...`, with no
`--no-vision` hint.

**The second report** ([issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6), a different owner): an ASUS
Ascent GX10 on the stock driver 580.142 (CUDA 13.0). The prebuilt 0.4.4 refused to start there, as it should for a
CUDA 13.5 build. Built from source with CUDA 13.0 (nvcc 13.0.88) and DGX OS's GCC 13.3 (`NIBBLER_CXX=g++`), the
first prompt stopped with an illegal instruction: the same ptxas 13.0 fault 0.4.6 works around (no L2 cache hint on
`cp.async` below CUDA 13.5), found on their own with `compute-sanitizer` and fixed the same way. Server 0.4.5 with that
change, RadixArk's checkpoint, 196,608 tokens of context, 8 slots:

- the start said `driver 13000, runtime 13000`; the kernel tests gdn, qsa, hc, prod and moe passed (head and ple need
  `NIBBLER_MODEL_DIR` pointed at RadixArk's checkpoint, see the [test page](linux-spark-tests.md));
- `spark-check.py`: all checks passed. Writing C++ 194.6 tok/s with 58 % of the drafts taken; think then answer
  287.8 tok/s; reading 4K 6,226 and 32K 6,282 tok/s; four requests at once 374 tok/s in all; a picture's 281 tokens
  in 108 ms;
- load 46 s at 0.97 GB/s with `O_DIRECT`, from a disk slower than the internal NVMe;
- against vLLM on the same machine with the same weights (their own runs, 0.4.4 built with CUDA 13.0; vLLM with
  MTP-3): one request writing 216 against 87 tok/s, 8 agents at once 503 against 300 tok/s, a 24K-token prompt read in
  3.7 against 4.4 s, and the same score on their graded question set (71 of 72).

What to look at:

- **The driver.** DGX OS 7 ships driver 580 with CUDA 13.0, and since 0.4.6 Nibbler is built with CUDA 13.0 for it
  (see [Requirements](#requirements)). On an older driver the server refuses to start with a message that says so
  (its own check: the driver must support the CUDA runtime it was built with), and the installer stops. First report:
  0.4.5, built with CUDA 13.5, ran on 620.73.04 (updated by hand, Secure Boot off); on the stock 580.178.04 it
  refused, as it should for that build, though with the Windows wording and too late (see above). Second report: an
  own CUDA 13.0 build of 0.4.5 with 0.4.6's compiler fix ran on the stock 580.142, all checks passed. The 0.4.6
  package itself has not been run on a DGX Spark yet: a report from a Spark on the stock driver is welcome.
- **Memory.** The first log line of a start says `unified memory` and prints both what CUDA calls free and
  `/proc/meminfo`'s MemAvailable; the plan uses the second (CUDA counts the page cache as used there). Under WSL the
  line says `not unified`. If a Spark says `not unified`, the detection is wrong. First report: `unified memory`.
- **Loading.** The start's `load read path:` line should say `O_DIRECT` (the weights then leave nothing in the page
  cache). The NVMe can read about 11 GiB/s; a load should take seconds, not the minutes it takes under WSL. First
  report: load 14.3 s, start-up 17.8 s. Second report: 46 s at 0.97 GB/s from a slower disk. Third report
  ([issue #7](https://github.com/HelgeMagnusKeck/Nibbler/issues/7), 0.4.5): load 9.91 s, of which 6.5 s went into
  pinning the mapped memory with `cudaHostAlloc` before the first read, and the reads ran at about 13 GB/s. Pinning
  is done differently since (see [Start time and pinned memory](#start-time-and-pinned-memory)), and the start log
  now splits the rest of the start into steps.
- **Pinned memory.** Whether the kernel reserves a large CMA area (`CmaTotal` in `/proc/meminfo`), which pinned
  memory cannot use, and whether `O_DIRECT` reads go straight into CUDA's pinned memory (if not, the load report names
  the stand-in it took). First report: CmaTotal 0, and straight into pinned memory.
- **Speed.** The DGX Spark's memory runs at 8533 MT/s (273 GB/s), the laptop's at 9400 MT/s: decode, which is bound
  by memory reads, is expected to be somewhat slower there, prompt reading maybe faster (140 W against the laptop's
  45-80 W). First report: the numbers above, one run of `spark-check.py`; its tests differ from the README's
  benchmark, so they do not compare one to one with the laptop's.
- **Staying awake.** A DGX Spark without a monitor, at the login screen, may suspend after about 20 minutes
  (reported by users): switch that off in the system's power settings if the server should stay reachable.
- **Kernel page compaction.** In another engine's two-Spark setup (vLLM), the kernel's proactive compaction stalled
  the server for 4-5 s about every 37 s, about a tenth of its throughput; `vm.compaction_proactiveness=0` turned it
  off. Whether it touches Nibbler is not known yet. `spark-check.py` prints the current value (the kernel's default is
  20); `sudo sysctl -w vm.compaction_proactiveness=0` sets 0 until the next boot, a file in `/etc/sysctl.d/` for
  good. Neither the installer nor the scripts change it.
- **The page cache.** The side file goes through the page cache twice at the start (its hash, then its matrices);
  the server then drops it from the cache (`POSIX_FADV_DONTNEED`), as the loader does with the checkpoint's blocks,
  so the 0.76 GB do not stay there.
- **Building there.** DGX OS's own GCC is 13; `build.sh` uses `g++-14` (`sudo apt install g++-14`), which is what
  the project builds and tests with. One user built it with GCC 13.3 too (`NIBBLER_CXX=g++ bash build.sh ...`). A program built
  on the laptop runs on the Spark: the laptop's CPU features are a subset of the Spark's (same chip).

## Differences from Windows

<!-- DIFFERENCES: the orchestrator completes this section from the port's reports. -->

What a user sees:

| | Windows | Linux |
| --- | --- | --- |
| Machine | N1X laptops, Windows 11 on Arm | DGX Spark, DGX OS 7 (aarch64) |
| Package | `Nibbler-<version>-win-arm64.zip`, `Install Nibbler.cmd` | `Nibbler-<version>-linux-arm64.tar.gz`, `install.sh` |
| Install folder | `%LOCALAPPDATA%\Nibbler` | `~/.local/share/nibbler` |
| Program | `bin\nibbler.exe` | `bin/nibbler` |
| GPU memory | a share of the memory, set in the NVIDIA app; the installer checks it against the RAM left to Windows | one pool for Linux and the GPU; nothing to set |
| Downloads | BITS, else `curl.exe` | `curl` |
| Start, stop | Start Menu shortcuts; the server in a window of its own, its output also in `logs\` | `start-nibbler.sh`, `stop-nibbler.sh`; in the terminal, or as a systemd user service with its output in the journal |
| Start by itself | a shortcut in the Startup folder, at sign-in | the systemd user service, with the user session; at boot with lingering |
| Stopping | the process is ended | SIGTERM: the server ends its requests and exits with 0 |
| Nibbler App | installs, starts and configures the server | the same, App 0.3.3 or newer (Linux arm64) |
| Pictures | yes | yes |
| Video | with FFmpeg 8.1 on the PATH | with FFmpeg on the PATH; Ubuntu's 6.1 gives frames that differ by up to 3 levels |
| `--model-dir`, `--source`, `--checkpoint`, `settings.json` | the same meaning on both | |
| Signals | Ctrl+C | SIGINT, SIGTERM and SIGHUP stop cleanly; a second signal ends a stop that hangs |
| Server's own host names | the computer name and its DNS name | the kernel's host name, its first label and `<label>.local` |
| Picture downloads by URL | WinHTTP: system proxy; its timer fires late (a 1.5 s limit after about 3.4 s); public addresses only unless `--image-fetch-private`: the server looks the name up, has WinHTTP connect to a checked address and reads the connected address back after sending; certificate checking fetches no AIA URLs (a site without its intermediate certificate fails unless Windows has it); through a proxy, https names the host (the proxy must refuse private destinations) | libcurl: proxy from `http_proxy`, `https_proxy`, `all_proxy`, `no_proxy` (read by the server, libcurl's own reading off); limits on time; errors without a WinHTTP twin read `libcurl error N`; public addresses only unless `--image-fetch-private`: direct, checked on the address of each connection before it is made; through a proxy, the name looked up here (refused when it does not resolve or an address is not public) and the proxy given the checked address (plain http in the request line, https and SOCKS as the target) |
| A client that pipelines a request and then closes | not noticed until the request ends | noticed at once |
| Per-process GPU memory (dashboard) | shown | not available (it needs NVML) |

What a developer sees:

- Platform code is a pair, `#ifdef _WIN32` (the Windows code, as it was) and `#else` (Linux calls used directly), or
  a file `<name>_linux.cpp` beside the Windows one. Small shared calls are in `src/sys/linux.h`.
- GCC 14 in place of MSVC. The root sets `-fsigned-char` (MSVC's `char` is signed on Arm64, GCC's is not) and
  `-ffp-contract=off` (GCC would fuse `a*b+c` into one rounding, MSVC does not), so both compute the same.
- The system's libcurl stands in for WinHTTP (pictures and videos by URL). FFmpeg is an external program on both.
- No NVML: `gpu::process_memory()` is an error on Linux.
- Tests with stored references need the checkpoint the references were made with (RadixArk's 11 shards).

<!-- /DIFFERENCES -->
