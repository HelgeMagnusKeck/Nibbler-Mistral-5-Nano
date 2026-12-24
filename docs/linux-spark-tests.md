# Testing Nibbler on a DGX Spark

Nibbler's Linux version was written for the NVIDIA DGX Spark, but its developer has no DGX Spark. It was built and
tested under WSL 2 on a laptop with the same chip (the RTX Spark N1X): there everything passes, and the answers
are the same as under Windows, bit for bit. What only a real DGX Spark can show is listed below. If you have one,
this page takes you through a first run and tells you what to send back.

**Time:** about an hour, most of it the 45 GB model download. **Needs:** a DGX Spark with DGX OS 7 and its stock
NVIDIA driver 580 or newer (CUDA 13.0; see [section 2](#2-install)), 50 GB of free disk space, the internet, no
`sudo` for Nibbler itself. Nothing is installed system-wide, and `uninstall.sh` removes everything again.

**The first report** ([issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6), one run on a Dell GB10, DGX
OS 7.5.0, driver 620.73.04 / CUDA 13.5, server 0.4.5 with the installer's defaults: 8 slots, 196,608 tokens of
context): unified memory detected, no CMA limit, `O_DIRECT` straight into pinned memory; plan 40.24 GiB block +
25.07 GiB pinned of 116 GiB free; load 14.3 s, start-up 17.8 s; `spark-check.py` passed all 8 checks, writing C++
176.0 tok/s (51 % of drafts taken), reading 4K / 32K 5,760 / 5,846 tok/s, four at once 375 tok/s, pictures work.
Ctrl+C stopped it cleanly; `--service` was ready after 18 s and `stop-nibbler.sh` worked (118.0 of 122 GB available
afterwards). Before that, on the machine as it came (DGX OS 7.5.0, kernel 7.0.0-1025-nvidia, driver 580.178.04 /
CUDA 13.0; the DGX Dashboard offered nothing newer), the 0.4.5 installer only warned about the driver and its plan
said the server would start, and the server then refused with the Windows wording of its driver message. Both are
fixed since, and since 0.4.6 the Linux version is built with CUDA 13.0, which the stock driver 580 runs (see
[section 2](#2-install)). More reports are still welcome: a Spark on the stock driver, other machines and settings
above all.
The details:
[docs/linux.md](linux.md#the-first-run-on-a-dgx-spark).

**Nothing is sent anywhere by itself.** You copy the outputs into a report yourself (see
[What to send back](#what-to-send-back)). Read them before you post them: the start log names folders, and so your
user name.

## 1. The machine

```bash
cat /etc/dgx-release 2>/dev/null | head -5; uname -r
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
nvidia-smi | head -4
grep -E 'MemTotal|MemAvailable|CmaTotal|CmaFree' /proc/meminfo
free -g
```

Keep the output for the report. Before going on, stop other model servers (vLLM, Ollama, llama.cpp, TensorRT-LLM
containers): the server needs about 70 GB of the 128.

## 2. Install

Download `Nibbler-<version>-linux-arm64.tar.gz` from the [releases](https://github.com/HelgeMagnusKeck/Nibbler/releases)
(or build it yourself, see [section 8](#8-optional-build-from-source-and-run-the-test-programs)), then:

```bash
tar -xzf Nibbler-<version>-linux-arm64.tar.gz
cd Nibbler-<version>-linux-arm64
./install.sh 2>&1 | tee ~/nibbler-install.log
```

The installer checks the machine first, then downloads the model files and checks each one's SHA-256. Answer "no"
when it asks about starting Nibbler by itself (you can turn that on later). Its last lines are the server's own
memory plan (`nibbler --plan`).

**The driver.** Since 0.4.6 Nibbler for Linux is built with CUDA 13.0, which DGX OS 7's stock driver 580 runs: no
driver upgrade by hand, no change to Secure Boot. A newer driver runs it too. `nvidia-smi | head -4` shows
`CUDA Version: 13.0` or newer. On a driver for an older CUDA the server refuses to start (its own check: the driver
must support the CUDA runtime the program was built with), and the installer stops with a failed driver check that
names the driver to install. One owner built 0.4.5 with CUDA 13.0 and the compiler fix 0.4.6 carries and ran it on
the stock driver 580.142 with all checks passing; the 0.4.6 package itself has not been run on a DGX Spark yet: your
report is the first that can show it.

The first report shows what 0.4.5 did on the stock driver (580.178.04, CUDA 13.0, kernel 7.0.0-1025-nvidia): the
installer only warned, with `sudo apt update && sudo apt full-upgrade` as the fix, its last check said `[ok] nibbler --plan: the server would start`, and the server refused with the message written for
Windows ("Update the NVIDIA driver to 616.41 or later ... NVIDIA app > Drivers", inside "the vision tower did not
start ... start with --no-vision"). The DGX Dashboard lags behind the driver versions NVIDIA supports, so the owner
updated the driver by hand to 620.73.04 (CUDA 13.5) from NVIDIA's CUDA apt repository, with Secure Boot off, and 0.4.5
ran; that still works, since a newer driver runs older CUDA. Since then the build needs only CUDA 13.0; on a driver
for an older CUDA the installer fails the driver check, `start-nibbler.sh --plan` says the server would not start
(`"ok": false` with the driver message), and the server says `nibbler: the NVIDIA driver is too old: ... Install an
NVIDIA driver for CUDA 13.0 or newer ...` before anything else.

## 3. What a start would take

```bash
~/.local/share/nibbler/start-nibbler.sh --plan
```

It prints JSON: what the server would put where, and whether it fits now. Starts nothing.

## 4. Start the server

```bash
~/.local/share/nibbler/start-nibbler.sh 2>&1 | tee ~/nibbler-start.log
```

Wait for the line `nibbler: engine, qwen4-35b-a3b-nibbler on http://127.0.0.1:8085`. On the laptop under Windows
that takes about 10 s; from a DGX Spark's NVMe it should be seconds too.

**Look for these lines** in the output (the report needs them):

| Line starts with | What it should say on a DGX Spark |
| --- | --- |
| `device:` | the GPU's name, cc 12.1, 48 SMs, the driver's and the runtime's CUDA versions |
| `memory:` | `unified memory: the RAM of /proc/meminfo` (and **not** `not unified`: that would be a wrong guess of Nibbler's; under WSL it is right) |
| `load ` | the load time and GB/s |
| `load read path:` | `O_DIRECT`; anything else names what stood in for it and why |
| `load pinning:` | how the ~20 GiB of pinned memory was made and how long it took (since 0.4.7; issue #7: 6.5 s with `cudaHostAlloc`) |
| `start steps (s):` | where the engine's start went, step by step (since 0.4.7) |
| `nibbler: start` | the whole start in parts: model files, tokenizer and GPU, vision tower, engine (since 0.4.7) |
| `load steps` | the load by step |
| `memory plan:` | how much it took and from where |

If the server does not start, the last 30 lines of the output are the report.

## 5. The check

In a **second terminal**, from the unpacked folder of step 2:

```bash
python3 -I spark-check.py
```

It asks the running server for code, a short answer after thinking, a description of a picture it draws itself,
a read of 4K and 32K tokens, and four answers at once, and prints one line per check. It takes about a minute and
writes the whole report to `spark-check.json`. (`--port`, `--api-key` if you changed those; `--quick` skips the
long read and the four at once.)

For comparison, the same script on the laptop with the same chip (2026-12-19, 4 slots, 64K context; the speed
drifts by about 10 % from run to run):

| Check | Laptop, Windows (1 run) | Laptop, WSL 2 (2 runs) |
| --- | --- | --- |
| write C++ (1024 tokens) | 206 tok/s | 186-198 tok/s |
| read 32K | 6,633 tok/s | 5,702-6,802 tok/s |
| four at once | 436 tok/s | 405-450 tok/s |

The DGX Spark's memory is about 9 % slower than the laptop's (273 against 301 GB/s), so writing should be a little
slower. Its power limit is higher, so reading might be faster. Nobody knows yet: that's what this test is for.

## 6. Stopping, and the service

Press **Ctrl+C** in the first terminal. The server should finish within a few seconds; the last line of
`nibbler-start.log` and `echo ${PIPESTATUS[0]}` (exit code 0 expected) go into the report. Then the background way:

```bash
~/.local/share/nibbler/start-nibbler.sh --service     # waits until the server answers, then prints the dashboard
python3 -I spark-check.py --quick
~/.local/share/nibbler/stop-nibbler.sh
journalctl --user -u nibbler.service --no-pager | tail -20
```

`stop-nibbler.sh` waits until the memory the server held is free again and says how long that took (`... GB came
back, N s after the end`, or nothing of the kind when it was free at once). Its last lines go into the report:
another engine's DGX Spark setup saw 30-60 s, and a start in that time would plan with less memory.

With `"listen": "0.0.0.0"` in `settings.json`, `--service` prints, after `Dashboard: http://127.0.0.1:8085/`, the
address other machines use (`From other machines: http://<address>:8085/`, the first IPv4 address of
`hostname -I`) and, while `apiKey` is empty, a reminder to set one. With one specific address in `listen` it waits
for the server at that address.

## 7. Optional: staying awake

A DGX Spark that nobody is logged in to may suspend after about 20 minutes (reported by other users). Start the
service, leave the machine alone for half an hour, then run `python3 -I spark-check.py --quick` from another machine
through an SSH session, or locally. Did it still answer?

## 7b. Optional: time the start's pinning

Since 0.4.7 the Linux version pins its host memory differently: threads fault the pages in, then one
`cudaHostRegister` pins them, where 0.4.6 and older take one `cudaHostAlloc` (6.5 s of a 9.9 s load in
[issue #7](https://github.com/HelgeMagnusKeck/Nibbler/issues/7)). Under WSL the new way is 4-5 times faster; on a
DGX Spark nobody has timed it yet. Four starts compare the ways; stop each with Ctrl+C once the line
`nibbler: engine` appears:

```bash
s=~/.local/share/nibbler/start-nibbler.sh
$s 2>&1 | tee pin-default.log
NIBBLER_PIN_MODE=alloc $s 2>&1 | tee pin-alloc.log      # the old way
NIBBLER_PIN_HUGE=1 $s 2>&1 | tee pin-huge.log           # transparent huge pages
NIBBLER_PIN_OVERLAP=0 $s 2>&1 | tee pin-first.log       # pinning before the reads (0.4.7's default)
grep -E '^load|^start steps|^nibbler: start' pin-*.log
```

The `grep` lines go into the report. If one way is clearly faster, a `python3 -I spark-check.py --quick` against a
server started that way shows whether it writes as fast (the pinned memory holds the n-gram table, which every
token reads from). With the source of [section 8](#8-optional-build-from-source-and-run-the-test-programs), the lab
program `lab_pin` times the pinning alone and how fast the GPU reads the memory afterwards:

```bash
./build.sh pin lab/pin
for a in "alloc 20" "reg 20 16 0" "reg 20 16 1" "reg 20 16 0" "alloc 20"; do tools/gpu.sh build/pin/bin/lab_pin $a; done
```

## 7c. Optional: kernel page compaction

`spark-check.py` prints the kernel setting `vm.compaction_proactiveness` (line `note compaction`). In another
engine's setup on DGX Sparks (vLLM) the kernel's background compaction stalled the server for 4-5 s about every 37 s,
and 0 turned it off; nobody knows yet whether it touches Nibbler. If the value is not 0, two runs of the check with
the server running compare (the setting goes back to its value at the end):

```bash
old=$(cat /proc/sys/vm/compaction_proactiveness)
python3 -I spark-check.py --out compaction-default.json
sudo sysctl -w vm.compaction_proactiveness=0
python3 -I spark-check.py --out compaction-off.json
sudo sysctl -w vm.compaction_proactiveness=$old
```

Both runs' lines go into the report. The speed drifts by a few percent from run to run, so only a clear difference
counts.

## 8. Optional: build from source and run the test programs

For those who want to dig deeper. It needs `sudo` for the compilers:

```bash
sudo apt install g++-14 cmake ninja-build libcurl4-openssl-dev
# CUDA 13.0's compiler and headers, from NVIDIA's repository for ubuntu2404/sbsa:
sudo apt install cuda-minimal-build-13-0 cuda-cccl-13-0
git clone https://github.com/HelgeMagnusKeck/Nibbler.git && cd Nibbler
bash build.sh main all                    # a few minutes on a DGX Spark; binaries in build/main/bin
```

(`bash build.sh` and `bash tools/gpu.sh` always work; `./build.sh` needs the file's executable bit, which older
copies of the public repository lack.)

Then, with the model files of the installation:

```bash
export NIBBLER_MODELS=~/.local/share/nibbler/models
b=build/main/bin
for t in json_tests net_tests media_tests text_tests chat_tests server_tests; do $b/$t > $t.log 2>&1; echo "$t: exit $?"; done
bash tools/gpu.sh $b/probe 2048 | tee probe.log          # memory and launch speeds of this machine
bash tools/gpu.sh $b/gpu_basics; bash tools/gpu.sh $b/load_placement
for t in kern_gdn_tests kern_qsa_tests vision_kernels; do
  bash tools/gpu.sh -t 300 $b/$t > $t.log 2>&1; echo "$t: exit $?"; done
```

Skip seven programs: they need the checkpoint their stored references were made with, RadixArk's 11-shard
checkpoint, which Nibbler no longer installs. They find each tensor by the shard and offset that
`docs/spec/tensors-main.tsv` lists for it, and NVIDIA's checkpoint (4 shards, the one the installer puts in place)
holds the same tensors in other files. With NVIDIA's they end with exit code 1 ("FAIL reading
.../model-00006-of-00011.safetensors", "cannot read lm_head.weight"), which says nothing about Nibbler. They are
`load_tensors` (compares the loaded index with that table), `kern_prod_tests`, `kern_moe_tests`, `kern_head_tests`,
`kern_hc_tests`, `kern_ple_tests` and `kern_draft_tests` (and `kern_head2_tests`, `k8_tests` and `moe8_tests`, which
this page does not run). Only with a copy of that checkpoint of your own:

```bash
export NIBBLER_MODEL_DIR=<the folder of that checkpoint>
bash tools/gpu.sh -t 300 $b/load_tensors > load_tensors.log 2>&1; echo "load_tensors: exit $?"; grep -E 'read path|load ' load_tensors.log
for t in kern_prod_tests kern_moe_tests kern_hc_tests kern_head_tests kern_draft_tests kern_ple_tests; do
  bash tools/gpu.sh -t 300 $b/$t > $t.log 2>&1; echo "$t: exit $?"; done
```

Every program prints what it checked and ends with exit code 0 (passed) or 1. `probe.log` is the most interesting
one: the laptop reads its GPU memory at about 282 GB/s, and a kernel launch plus wait takes 18 us.

## What to send back

Open an issue at [github.com/HelgeMagnusKeck/Nibbler/issues](https://github.com/HelgeMagnusKeck/Nibbler/issues) with
the title "DGX Spark test report" and paste:

1. The output of [section 1](#1-the-machine).
2. Anything the installer warned about (`~/nibbler-install.log`).
3. The lines of [section 4](#4-start-the-server)'s table from `~/nibbler-start.log`, or its last 30 lines if the
   server did not start.
4. The output of `spark-check.py` (its lines are enough; `spark-check.json` if you like).
5. The exit code after Ctrl+C, whether the service started and stopped, and the last lines of `stop-nibbler.sh`.
6. If you did them: section 7's result, section 7b's lines, section 7c's lines, and section 8's exit codes and
   `probe.log`.

Before you post, look for your user name, host name and network addresses in what you paste, and remove them.

Thank you!
