<h1><img src="docs/readme/mark.svg" height="26" alt=""> Nibbler</h1>

**Streams 4-bit weights at memory speed.**

Nibbler is a high-performance, lightweight inference server for **Qwen4-35B-A3B**, a coding model, in NVIDIA's 4-bit
NVFP4 format. It is written from scratch in C++ and CUDA for the **NVIDIA RTX / DGX Spark** platform, and it does one
thing: run this one model on this one chip as fast as the memory can deliver its weights. It runs on **Windows** (the
RTX Spark N1X laptops) and on **Linux** (the NVIDIA DGX Spark, whose GB10 is the same chip).

<p align="center">
  <img src="docs/readme/stats.svg" alt="1,249 tok/s rewriting a C++ file, 575 tok/s editing a file, 264 tok/s writing new code, 572 tok/s with 8 requests at once, 8,382 tok/s prefill at its fastest, 411 tok/s mean speed of 15 writing tests" width="100%">
</p>

- **Fast.** 220-260 tokens a second on new code and up to 1,250 rewriting a file. It writes code faster than every
  other engine we have measured for this model on the RTX Spark laptop ([Speed](#speed)).
- **Lightweight.** The whole server is an 8 MB download: one program, with no Python, no runtime and no CUDA
  libraries to install. It loads the model in 10 to 15 seconds. (The model itself is a separate 45 GB download.)
- **Measured against the original model.** Against Qwen's original BF16 model, run by llama.cpp, Nibbler's output
  differs by a mean KL divergence of 0.064 on prose and 0.027 on code, with 89.8 % and 95.7 % the same most likely
  token. That is closer than llama.cpp gets with the same NVIDIA NVFP4 weights (0.076 and 0.030). The experts are read
  exactly as NVIDIA shipped them, and every other saving has to pass a quality gate. Most of the distance is NVIDIA's
  4-bit format itself ([Accuracy against the original BF16 model](#accuracy-against-the-original-bf16-model)).
- **Made for coding agents.** It speaks the OpenAI and Anthropic APIs, with tool calls, thinking, pictures, videos
  (with FFmpeg installed), a context of up to 1M tokens, several requests at once and a cache for long conversations ([Features](#features)).
- **Yours alone.** It runs entirely on your machine, with no cloud and no account, and it answers only this computer
  unless you open it to your network.
- **Windows and Linux.** The same server, the same APIs and settings on both: a zip with an installer for Windows 11
  on Arm, a tar.gz with an installer and a systemd service for DGX OS ([Install](#install)).

<p align="center">
  <a href="https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4"><img src="docs/readme/nvidia.svg" alt="nvidia/Qwen4-35B-A3B-NVFP4: NVIDIA's NVFP4 checkpoint, now Nibbler's default; GPQA Diamond 86.7 (BF16 86.5), mean NLL 3.7262 (RadixArk 3.7257)" width="100%"></a>
</p>

> **New: NVIDIA's own checkpoint.** Nibbler now runs
> **[nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4)**, which NVIDIA quantized from
> Qwen's official Qwen4-35B-A3B. It is the default for new installations, and on Nibbler's quality set it scores the
> same as the RadixArk checkpoint Nibbler was built on ([The model files](#the-model-files)).

> **New in 0.4.8: many agents keep their conversations, Linux starts a few seconds sooner** (from a DGX Spark owner's
> runs, [issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6)).
> - When the conversation cache is full, older versions of a conversation (an agent's turn branches off the one
>   before) are dropped before other agents' current conversations. `/metrics` `engine.cache` says why it drops one.
> - On Linux the memory for the weights is pinned while the model is read (3-4 s faster per start on a GB10);
>   `NIBBLER_PIN_OVERLAP=0` pins first, as in 0.4.7.
>
> **New in 0.4.7: 64 GB machines, many agents, faster Linux starts.**
> - **64 GB:** the CUDA graphs no longer take an extra 0.87 GiB of thread stack, and `--plan` now counts the graphs
>   and the driver's headroom, so it says "does not fit" before a start instead of failing during it. The share advice
>   stays within the NVIDIA app's cap (3/4 of installed memory: 48 GB on 64). A 64 GB Surface Laptop Ultra runs
>   pictures, 80K tokens of context and 140-200 tok/s ([docs/memory.md](docs/memory.md)).
> - **Many agents:** more resume points by default (8 per slot), on Linux a conversation cache that holds every
>   slot's context (up to 64 GiB), `--prompt-slice-ms` for agents' first tokens, cache counts in `/metrics`
>   ([docs/linux.md](docs/linux.md#many-agents-long-contexts)).
> - **Linux starts:** the ~20 GiB of pinned memory is made by several threads (4-5x faster under WSL), and the start
>   log says where the time goes ([docs/linux.md](docs/linux.md#start-time-and-pinned-memory)).
> - `cache_prompt: false` now reads cold and keeps nothing, as in llama.cpp.
>
> Since 0.4.6 the Linux build uses CUDA 13.0, so a DGX Spark runs Nibbler on DGX OS's own driver 580
> ([Linux (DGX Spark)](#linux-dgx-spark)). Three DGX Spark owners have run Nibbler; one ran the 0.4.7 package as
> downloaded on the stock driver 580 and every check passed ([issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6)).
> More reports are welcome ([test page](docs/linux-spark-tests.md)).

Nibbler serves **Qwen4-35B-A3B** (the 4-bit NVFP4 checkpoint) with the **DFlash 2** drafter, and nothing else. It
is built for **one chip**: the NVIDIA N1X of the Surface Laptop Ultra (Blackwell GPU, sm_121a, 48 SMs, 128 GB
LPDDR5X that the GPU and the system share), which is also the GB10 of the DGX Spark. It has no portability layer, no
fallbacks and no "if the GPU supports" branches. Every kernel is written for this chip, and every trick is kept only
if a measurement on it says it pays.

The server is **our own code** where the speed is: about 47,000 lines of C++23 and CUDA, built on the C++ standard
library, the CUDA runtime and the system's own calls (the Win32 API on Windows, POSIX and libcurl on Linux), with no
Python. Every GPU kernel is our own, the vision tower's
included. The one library by others in the server is stb_image, which decodes pictures (see [License](#license)).
Other engines (Basalt, Strata, llama.cpp) and the reference PyTorch model were read to understand the model, never
copied.

A [*nibble*](https://en.wikipedia.org/wiki/Nibble) is 4 bits, half a byte. Nibbler eats them at memory speed.

**Want to run it?** You need a machine with this chip ([Requirements](#requirements)). Then ([Install](#install)):

- **Windows, the server on its own:** unpack the release zip and double-click its installer. It needs nothing else.
- **Windows, with the [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App):** an optional Windows app that
  sets up the server and the model for you and starts and stops it with one click.
- **Linux (DGX Spark):** unpack the release tar.gz and run `./install.sh`. Stock DGX OS 7 with its driver 580 is
  enough. No `sudo` for the install, no Docker.

## Contents

- **What it is:** [Features](#features)
- **Why it is fast:** [Speed](#speed) · [Benchmarks](BENCHMARKS.md) ·
  [How it gets its speed](#how-it-gets-its-speed) · [How it is measured](#how-it-is-measured)
- **How accurate it is:** [Accuracy against the original BF16 model](#accuracy-against-the-original-bf16-model) ·
  [Fast without shrinking the model](#fast-without-shrinking-the-model)
- **Run it:** [Requirements](#requirements) · [Install](#install) · [API compatibility](#api-compatibility) ·
  [Pictures and video](#pictures-and-video)
- **Work on it:** [Running it from the repository](#running-it-from-the-repository) ·
  [Repository map](#repository-map) · [License](#license)

## Features

**Speed and quality**

- **Fast on the RTX / DGX Spark** (measured on the RTX Spark laptop): 220-260 tok/s writing new code, 540-1,250 tok/s rewriting or editing a file with wide copy
  rounds on (520-830 without), 130-160 tok/s writing prose, 7,600-8,400 tok/s prefill (reading the prompt) up to 128K tokens and 5,582 at 1M ([Speed](#speed)).
- **Speculative decoding, chosen every round:** the DFlash 2 drafter guesses 7 tokens, or prompt lookup up to 31 when
  the answer copies the prompt (up to 127 once a copy is confirmed, with wide copy rounds on). Sampled requests use
  speculative sampling.
- **Several requests at once:** 8 slots by default (up to 32), 572 tok/s in total with 8.
- **Conversation cache:** an agent sends its whole conversation with every request; Nibbler reads only the new
  tokens, for several conversations at once.
- **Quality checked:** every 4-bit or 8-bit shortcut passes a gate against the same model run without shortcuts
  ([Fast without shrinking the model](#fast-without-shrinking-the-model)), and the whole server is measured against
  Qwen's original BF16 model on a third-party engine
  ([Accuracy against the original BF16 model](#accuracy-against-the-original-bf16-model)).

**For coding agents**

- **The APIs agents use:** OpenAI Chat Completions, Completions and Responses, Anthropic Messages, and the llama.cpp
  server's helper routes ([API compatibility](#api-compatibility)).
- **Up to 1M tokens of context,** the model's longest; 192K by default (`ctx` in `settings.json`, or the app's
  settings).
- **Thinking under control:** reasoning effort `off`, `low`, `high` or `xhigh`, thinking budgets, and a thinking that
  runs too long or in a loop is wrapped up so the model still answers.
- **Tool calls,** forced ones too. A client that shuffles its tools between requests keeps its cached prompt.
- **Images and video:** pictures (JPEG, PNG, BMP, GIF and more) in all three chat APIs, video when FFmpeg is on the
  PATH. The model's vision tower reads a 1024 x 1024 picture in about 0.1 s; a picture sent again comes from a
  cache. Text is read and written as fast as without image support
  ([Pictures and video](#pictures-and-video)).

**Seeing what it does**

- **A dashboard** at `http://127.0.0.1:8085/`: the slots, and what each agent is doing, thinking and calling as it
  streams.
- **A view into the model:** `/api/routes` gives every token's routed experts, 8 of 256 in each of the 40 layers,
  which the Nibbler App shows as they happen.

**Setting it up**

- **One-click install** on Windows: checks the machine, downloads and verifies the model, resumes broken downloads,
  can start with Windows, and has an uninstaller ([Install](#install)).
- **LAN access** with an API key, if you want it.

## Speed

All numbers are tokens per second, as each server's own timings report them, on this machine with nothing else
running, all three with the same coding speed test ([How it is measured](#how-it-is-measured)) and the same 4-bit
model. Nibbler was measured on 2026-12-10 with the server defaults and on 2026-12-17 as server 0.4.2 with its speed
options (its prefill on 2026-12-19 as 0.4.3, with one more of them, `--prompt-hc2`); Basalt 0.8.0 and llama.cpp
b13358 on
2026-12-17. Every number, with charts for every test: **[Benchmarks](BENCHMARKS.md)**.

```
Writing new code, one request             (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          FP4  ██████ 57-58
  Basalt             FP4  ███████████████▒▒ 149-166
  Nibbler RTX Spark  FP4  ██████████████████████▒▒▒▒ 224-257
  Nibbler DGX Spark  FP4  0 (not measured yet)

Rewriting a whole file                    (█ = 20 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          FP4  ████ 74-81
  Basalt             FP4  ███████████████▒▒▒ 291-358
  Nibbler RTX Spark  FP4  ████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 563-1,249 (wide copy rounds on)
  Nibbler DGX Spark  FP4  0 (not measured yet)

Writing prose: story, essay, letter, translation  (█ = 5 tok/s, mean of 6 tests)
  llama.cpp          FP4  ██████████ 48
  Basalt             FP4  █████████████████████ 103
  Nibbler RTX Spark  FP4  ███████████████████████████████████ 174
  Nibbler DGX Spark  FP4  0 (not measured yet)

8 requests at once, all together          (█ = 20 tok/s)
  llama.cpp          FP4  ███████ 134                          ~35 tok/s each (4 slots: the other 4 wait)
  Basalt             FP4  ████████████████████████ 481         ~61 tok/s each
  Nibbler RTX Spark  FP4  █████████████████████████████ 572    ~76 tok/s each
  Nibbler DGX Spark  FP4  0 (not measured yet)

Prefill: reading a 32K-token prompt       (█ = 200 tok/s)
  llama.cpp          FP4  █████████████ 2,547
  Basalt             FP4  ████████████████████████████████████ 7,198
  Nibbler RTX Spark  FP4  █████████████████████████████████████████ 8,298
  Nibbler DGX Spark  FP4  0 (not measured yet)

Prefill: reading a 256K-token prompt      (█ = 200 tok/s)
  llama.cpp          FP4  ██████████ 2,000
  Basalt             FP4  █████████████████████████████████ 6,665
  Nibbler RTX Spark  FP4  ██████████████████████████████████ 6,852
  Nibbler DGX Spark  FP4  0 (not measured yet)

Prefill: reading a 1M-token prompt        (█ = 200 tok/s)
  llama.cpp          FP4  out of GPU memory
  Basalt             FP4  ████████████████████ 4,051
  Nibbler RTX Spark  FP4  ████████████████████████████ 5,582
  Nibbler DGX Spark  FP4  0 (not measured with these tests yet)
```

The full run:

| Test (C++ / C# / JS) | Nibbler RTX Spark, speed options | Nibbler RTX Spark, defaults | Nibbler DGX Spark | Basalt 0.8.0 | llama.cpp b13358 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Write new code | 224 / 257 / 254 | 232 / 257 / 254 | 0 / 0 / 0 | 149 / 151 / 166 | 57 / 58 / 58 |
| Rewrite a whole file | **1,249** / 563 / 603 | 832 / 520 / 559 | 0 / 0 / 0 | 358 / 291 / 304 | 81 / 74 / 77 |
| Edit a file as an agent does | 575 / 543 / 560 | 544 / 520 / 530 | 0 / 0 / 0 | 314 / 284 / 287 | 81 / 78 / 77 |
| Write tests | 235 / 287 / 289 | 236 / 299 / 311 | 0 / 0 / 0 | 161 / 206 / 204 | 51 / 66 / 61 |
| Think, then code | 176 / 174 / 182 | 185 / 184 / 191 | 0 / 0 / 0 | 119 / 99 / 110 | 51 / 50 / 46 |
| **Writing, mean of the 15 tests' speeds** | **411** | 377 | 0 | 214 | 64 |
| Writing, all tokens over their writing time | 255 | 272 | 0 | 152 | 57 |
| Prose, mean of the 6 tests' speeds (story, essay, explanation, letter, rewrite, translation) | 174 | not measured | 0 | 103 | 48 |
| Prefill, a 4K / 32K / 128K-token prompt | 7,889 / 8,298 / 7,614 | 6,070 / 6,232 / 5,826 | 0 / 0 / 0 | 7,571 / 7,198 / 7,301 | 2,444 / 2,547 / 2,279 |
| Prefill, a 256K / 512K / 1M-token prompt | 6,852 / 6,359 / 5,582 | not measured | 0 / 0 / 0 | 6,665 / 5,469 / 4,051 | 2,000 / 1,623 / out of memory |
| 1 / 2 / 4 / 8 requests at once, all together | 262 / 419 / 466 / 572 | 256 / 344 / 451 / 589 | 0 / 0 / 0 / 0 | 155 / 257 / 370 / 481 | 49 / 89 / 138 / 134 |

- **Nibbler RTX Spark, speed options:** the Surface Laptop Ultra under Windows; 2026-12-17, server 0.4.2 (commit 37437a8), the app's benchmark with 128K
  context, 4 slots, wide copy rounds at 128, the 16-bit index copy (Key16) and the 8-bit prompt path with the chunked
  GDN scan and the two-term 4-bit experts. Requests at once in a second run the same day with 8 slots. Prefill on
  2026-12-19 with what became server 0.4.3 (commit aad6926: 0.4.2 plus `--prompt-hc2`, the faster hyper-connection
  kernels for prompt chunks, an option new in 0.4.3), 1M context, 8 slots, the 8-bit conversation cache and every prompt on
  the 8-bit path with all its options ([Benchmarks](BENCHMARKS.md) has the reads at every length, and the run of
  2026-12-17 without the new kernels: 7,048 in the mean against 7,454 now). Rewrites and edits gain from wide copy rounds; new code, tests and
  thinking never take a wide pass, and their differences from the defaults run are within the run-to-run noise below.
- **Nibbler RTX Spark, defaults:** 2026-12-10, master 114d7d9, server defaults, 192K context, 8 slots.
- **Nibbler DGX Spark:** not measured with these tests yet (0). A user's run of the Linux test page (0.4.5, defaults:
  8 slots, 192K context) gave writing C++ 176 tok/s, reading 4K / 32K 5,760 / 5,846 tok/s and four requests at once
  375 tok/s, other prompts than the table's; another user's own CUDA 13.0 build of 0.4.5 on the stock driver 580
  gave 194.6, 6,226 / 6,282 and 374 tok/s ([docs/linux.md](docs/linux.md#the-first-run-on-a-dgx-spark)).
- **Basalt 0.8.0:** the fastest engine for this model on this machine before Nibbler. Its own pack of RadixArk's
  NVFP4 checkpoint with the DFlash 2 drafter, 1M context, 8 requests at once, 8-bit conversation cache. Its prefill is
  close to Nibbler's up to 256K: Nibbler is faster at every length but 8K, by 3 to 5 % at 4K and from 64K to 256K and
  by 13 to 16 % at 16K, 32K and 512K; at 1M it reads 5,582 against 4,051 tok/s. Basalt is 1 % faster at 8K (8,348
  against 8,246). Nibbler writes faster in every test, 1.4 to 3.5 times as fast.
- **llama.cpp b13358:** NVIDIA's NVFP4 checkpoint converted to GGUF (the experts in its NVFP4 type, the rest BF16), the
  DFlash 2 drafter with 4 tokens, 256K context, its default 4 slots. With the drafter it does not start at 512K or
  more in a 64 GiB GPU share; the 512K read ran without it, and the 1M read ran out of GPU memory.
- **How the other two were measured:** the Nibbler App's benchmark sent by a script (the app's prompts and request
  body, each server's own timings), one test after another.
- **Prose:** [`tools/prosebench.py`](tools/prosebench.py), the same request body, 2026-12-17, all three engines in one
  session, the mean of two runs each; Nibbler 0.4.2 with 8 slots. Nibbler is 1.6 to 1.8 times as fast as Basalt in
  each of the 6 tests ([Benchmarks](BENCHMARKS.md#prose) has every test).

The rewrite and edit tests are fast because the answer mostly copies the prompt. For those, Nibbler drafts with
prompt lookup, up to 31 tokens per round, instead of the 7 of the DFlash drafter; with wide copy rounds on, up to
127 once a copy is confirmed.

## Accuracy against the original BF16 model

How far is what Nibbler computes from the model Qwen released? This test answers it the way quantizations are usually
compared, with llama.cpp's `llama-perplexity --kl-divergence` measures, and with a reference that Nibbler does not
compute itself: **Qwen's original BF16 model, run by llama.cpp**. Every engine reads the same tokens, and for every
position we compare the probability each one gives to every next token with the BF16 model's.

```
Distance from the BF16 model: mean KL divergence, lower is closer     (wikitext-2, █ = 0.002)
  llama.cpp, NVIDIA NVFP4                 ██████████████████████████████████████ 0.0764
  Nibbler 0.4.2, writing (as served)      ████████████████████████████████ 0.0637
  Nibbler 0.4.2, reading a prompt         ███████████████████████████ 0.0535
  Nibbler without its own shortcuts       █████████████████████████ 0.0504

Distance from the BF16 model: mean KL divergence, lower is closer     (code, █ = 0.001)
  llama.cpp, NVIDIA NVFP4                 ██████████████████████████████ 0.0299
  Nibbler 0.4.2, writing (as served)      ████████████████████████████ 0.0275
  Nibbler 0.4.2, reading a prompt         ███████████████████████ 0.0228
  Nibbler without its own shortcuts       ████████████████████ 0.0197
```

**What it shows:**

- **Nibbler runs NVIDIA's NVFP4 model closer to the original than llama.cpp does.** With every shortcut the server
  uses, Nibbler is at 0.0637 (prose) and 0.0275 (code); llama.cpp with the same NVIDIA weights, converted to GGUF, at
  0.0764 and 0.0299. It picks the same most likely token as the BF16 model more often (89.8 % against 88.8 % on prose,
  95.7 % against 95.7 % on code: equal within the error there), and its perplexity is closer (+0.8 % against +1.5 % on
  prose, +0.6 % against +0.8 % on code).
- **Nibbler's own shortcuts cost 0.013 (prose) and 0.008 (code)** in mean KL divergence: from 0.0504 / 0.0197
  without them to 0.0637 / 0.0275 with them. That is 1.2 and 0.7 points of same top token and 0.4 % and 0.3 %
  perplexity. They are what makes it fast ([How it gets its speed](#how-it-gets-its-speed)).
- **Most of the distance is NVIDIA's 4-bit checkpoint itself.** Without any shortcut, Nibbler still differs from the
  BF16 model by 0.0504 / 0.0197: mostly the NVFP4 format as NVIDIA quantized it, which every engine running this
  checkpoint inherits (llama.cpp's own run of it is further away still), plus the rounding of Nibbler's arithmetic
  (16-bit inputs to the 4-bit products). Nibbler runs NVIDIA's NVFP4 because its kernels are built for that format (FP4 decoded in
  registers straight into the tensor cores); it does not run GGUF files. NVIDIA reports its checkpoint level with
  BF16 on GPQA Diamond (86.7 against 86.5); this test measures the next-token distributions, which is stricter.
- **Reading a prompt is closer than writing** (0.0535 against 0.0637 on prose). Prompts of 4,096 tokens and more are
  read on the 8-bit path, whose dense matrices are 8-bit, with the two-term 4-bit expert inputs; writing uses the
  4-bit dense matrices, which read fewer bytes per token.
- **The 8-bit conversation cache (`--kv8`, an option that holds twice the context in the same memory) changes
  nothing measurable at these lengths:** 0.0639 against 0.0637 on prose, 0.0274 against 0.0275 on code. Its effect at
  long contexts is not measured here.

**Every number** (16,376 positions per text; ± is one standard error over the positions; "same top" is how often
the most likely next token is the BF16 model's; Δp is the change in the probability of the true next token):

*wikitext-2 (prose), BF16 perplexity 6.5085*

| Engine and form | Mean KLD | Median | 99 % | 99.9 % | Same top | Perplexity | ln(PPL / PPL BF16) | RMS Δp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nibbler 0.4.2, writing (as served) | 0.0637 ± 0.0014 | 0.0240 | 0.672 | 2.26 | 89.79 ± 0.24 % | 6.5627 | +0.0083 ± 0.0036 | 6.87 % |
| Nibbler 0.4.2, writing, with `--kv8` | 0.0639 ± 0.0013 | 0.0243 | 0.671 | 2.23 | 89.90 ± 0.24 % | 6.5520 | +0.0067 ± 0.0036 | 6.83 % |
| Nibbler 0.4.2, reading a prompt | 0.0535 ± 0.0012 | 0.0192 | 0.585 | 2.01 | 90.70 ± 0.23 % | 6.5388 | +0.0047 ± 0.0033 | 6.50 % |
| Nibbler without its own shortcuts | 0.0504 ± 0.0012 | 0.0175 | 0.550 | 2.19 | 91.00 ± 0.22 % | 6.5386 | +0.0046 ± 0.0032 | 6.12 % |
| llama.cpp, NVIDIA NVFP4 as GGUF | 0.0764 ± 0.0015 | 0.0284 | 0.811 | 2.52 | 88.76 ± 0.25 % | 6.6032 | +0.0145 ± 0.0037 | 7.54 % |

*Code (Nibbler's own C++ and CUDA sources), BF16 perplexity 1.9849*

| Engine and form | Mean KLD | Median | 99 % | 99.9 % | Same top | Perplexity | ln(PPL / PPL BF16) | RMS Δp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nibbler 0.4.2, writing (as served) | 0.0275 ± 0.0007 | 0.0015 | 0.322 | 0.93 | 95.71 ± 0.16 % | 1.9972 | +0.0062 ± 0.0023 | 5.71 % |
| Nibbler 0.4.2, writing, with `--kv8` | 0.0274 ± 0.0006 | 0.0015 | 0.318 | 0.95 | 95.84 ± 0.16 % | 1.9960 | +0.0056 ± 0.0022 | 5.62 % |
| Nibbler 0.4.2, reading a prompt | 0.0228 ± 0.0007 | 0.0012 | 0.253 | 0.71 | 96.00 ± 0.15 % | 1.9924 | +0.0038 ± 0.0021 | 5.09 % |
| Nibbler without its own shortcuts | 0.0197 ± 0.0005 | 0.0011 | 0.227 | 0.65 | 96.44 ± 0.14 % | 1.9904 | +0.0028 ± 0.0019 | 4.75 % |
| llama.cpp, NVIDIA NVFP4 as GGUF | 0.0299 ± 0.0007 | 0.0017 | 0.346 | 1.25 | 95.65 ± 0.16 % | 2.0003 | +0.0077 ± 0.0024 | 5.76 % |

**How it was measured** (2026-12-17; the scripts and steps are in [`tools/kld/`](tools/kld/README.md)):

- **The reference.** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as Qwen published it (revision
  c93e56b, 33 BF16 safetensors files, 105.8 GB), converted to a BF16 GGUF with llama.cpp's own converter
  (`convert_hf_to_gguf.py --outtype bf16`, b13358) and run by `llama-perplexity` of the llama.cpp b13358 release for
  Windows on Arm with CUDA: `-c 4096 --chunks 8 -fa on --kl-divergence-base`. The model does not fit the 64 GB the GPU
  gets, so `--fit on --fit-target 10240` moved part of the experts to the CPU and `-ot per_layer_token_embd=CPU` kept
  the n-gram table in system memory; that changes where it computes, not the BF16 weights.
- **The texts.** *Prose:* `wiki.test.raw` of wikitext-2-raw-v1 (llama.cpp's usual download), the text most published
  KL-divergence tables use. *Code:* Nibbler's own C++ and CUDA sources (`src/`, the files in path order, 463 KB),
  written in December 2026, after the model was released, so it cannot have seen them. Each is cut into 8 chunks of
  4,096 tokens by llama.cpp's tokenizer; as llama.cpp does, only the second half of each chunk is scored, so every
  scored position has at least 2,048 tokens before it: 16,376 positions per text.
- **The same tokens for every engine.** llama.cpp ran the same command on its NVFP4 GGUF file (on the GPU,
  `-ngl 99`). Nibbler read exactly the token ids llama.cpp scored, taken from the reference file, through the quality
  gate's scoring program (`tests/gate/gate_run`: one slot, no drafter, every position's distribution).
- **Nibbler's forms.** The engine of release 0.4.2 (0.4.3 computes the same unless `--prompt-hc2` is asked for),
  NVIDIA's checkpoint
  [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) (4 files, 43.7 GB) and the public
  dense side file, as the installer sets them up.
  - *Writing (as served):* exactly the precision groups the server uses by default (gdn, attn_q, attn_k, attn_o,
    shared, hc, head, moe_y, moe_a8, dense_a8, dense_w4), each position computed the way decoding computes it.
  - *With `--kv8`:* the same plus the 8-bit conversation cache, an option that is off by default.
  - *Reading a prompt:* the same groups computed the way prompts of 4,096 tokens and more are read (the 8-bit prompt
    path with the two-term 4-bit expert inputs, both on by default).
  - *Without its own shortcuts:* NVIDIA's checkpoint as shipped, the experts in NVFP4 and everything else in BF16,
    with Nibbler's kernels: the reference of Nibbler's own quality gate.
- **llama.cpp's candidate.** llama.cpp b13358 with NVIDIA's checkpoint converted to GGUF by its own converter (the
  experts in llama.cpp's NVFP4 type, the rest in BF16, 61.9 GB), run with the same command on the GPU.
- **The measures,** as llama.cpp defines them. KL divergence KL(BF16 ‖ X) per position, summed over the tokens
  to which the BF16 model gives a log-probability above -16. Same top: the most likely token is the BF16 model's.
  Perplexity of the true next tokens. llama.cpp stores the reference's log-probabilities as 16-bit values, so its
  BF16 perplexity on the scored positions is 6.5085 (6.5159 over the whole run).
- **Checked against llama.cpp itself.** Our script (`tools/kld/kld.py`) gives the same numbers as llama.cpp's own
  `--kl-divergence` run for its NVFP4 file on the prose text: mean KL divergence 0.07643 against 0.07647, median 0.02839
  against 0.02838, 99 % 0.8105 against 0.8104, same top 88.76 % in both.
- **One approximation, for Nibbler only.** Nibbler's scoring program returns its probabilities of the BF16 model's
  256 most likely tokens and of everything else together, so its KL divergence is computed over that partition. On
  llama.cpp's NVFP4 run, the same partition gives 1.5-2.5 % less than the full vocabulary (0.0746 instead of 0.0764
  on prose, 0.0295 instead of 0.0299 on code). Nibbler's mean KL divergences may therefore be up to about 3 % higher than shown, 0.065
  instead of 0.064 on prose; the order does not change.

**What this test does not cover:**

- **Basalt.** Its server returns at most 20 log-probabilities, and only for the tokens it writes itself, not for a
  given text, so it cannot be measured this way.
- **Long contexts.** The chunks are 4,096 tokens long. How each engine holds up at 128K or 1M tokens is not measured
  here (Nibbler's own gate checks its shortcuts on 34,860 positions of chat, code and agent traffic, against its
  unshortened engine).
- **Answers to tasks.** No benchmark of right answers (GPQA, LiveCodeBench) was run through Nibbler; the numbers above
  are next-token distributions, which every answer is drawn from.
- **Drafting.** It does not change the distribution: every drafted token is checked by the full model, and sampled
  requests use speculative sampling, so the writing form above is what drafted answers are drawn from too.
- **The error bars** treat positions as independent; neighbouring positions are not, so the true uncertainty is
  somewhat larger. The differences between Nibbler and llama.cpp NVFP4 on prose (0.013 against a standard error of
  about 0.002) is far outside it.

## Fast without shrinking the model

**How other engines often get their numbers.** Some other engines reach their speed records for this model by making
it smaller than its makers shipped it: experts re-quantized to about 3 bits, whole layers in FP8, attention that reads
fewer of the past tokens, one selection shared by many rows. Their speed claims seldom come with a measurement of what
that costs in answer quality.

**What Nibbler does instead.** None of that:

- **The experts stay as shipped.** The routed experts, the bulk of the model, are read in the checkpoint's own
  4-bit NVFP4, byte for byte. Nothing is re-quantized below what NVIDIA shipped.
- **Every lossy step must pass a quality gate** against the same model run without shortcuts (NVIDIA's checkpoint as
  shipped: the experts in NVFP4, everything else in BF16), on 34,860 positions of chat, code, copy and agent traffic
  (95 % bounds): KL divergence at most 0.005 per change (0.02 for all together), the same top choice on at least
  99.9 % of the positions where that model is sure, and at most +0.003 nats of next-token loss per change. As shipped,
  all changes together measure a mean KL divergence of 0.017 and agree with its top choice on 99.88 % of those
  positions. (Against Qwen's original BF16 model, on a third-party engine:
  [Accuracy against the original BF16 model](#accuracy-against-the-original-bf16-model).) The gate turned down 4-bit hyper-connection weights, 4-bit expert
  activations, dynamic expert skipping and 8-bit attention value and output weights in the middle layers; a
  selection shared by many rows was not built either, because it misses 6-32 % of the attention weight.
- **Drafting does not change the answer.** The full model checks every drafted token: greedy answers are the same
  tokens as without drafts, sampled answers follow the same distribution (speculative sampling).
- **Speed-ups that should change nothing are tested to change nothing.** Kernel rewrites, wide copy rounds, the
  16-bit index copy and the conversation cache are checked bit for bit against the plain path.
- **What does cost precision is opt-in and documented.** A few options for faster prompt reading trade a little
  precision; they are off by default, and their measured cost is written next to them. One is on by default because
  it moves long prompts *closer* to the model without shortcuts: the two-term 4-bit expert inputs for prompts of 4,096
  tokens and more (KL divergence 0.0115 against 0.0185 without it, and reading about 4-5 % faster).

The speed comes from engineering for one chip instead: kernels that stream the 4-bit weights at the GPU's read
ceiling, one CUDA graph per round with no idle gaps, the 16-bit layers trimmed to 4 or 8 bits only where the gate
allows it, and more accepted tokens per pass from drafting ([How it gets its speed](#how-it-gets-its-speed)).

## How it gets its speed

### Bytes decide the speed

Writing text one token at a time is not limited by arithmetic on this GPU. It is limited by **reading the weights**.
To produce a token, the model has to read every weight it uses once: the attention and dense layers, the output
head, and the 8 of 256 experts the router picks in each of the 40 layers. As shipped, that is 4.84 GiB per token. The
GPU can read its memory at about 280 GB/s, so a pass over the weights takes about 18 ms, and the tensor cores sit
mostly idle while the bytes arrive.

```
  GPU memory (256 bits wide)                               the GPU (48 SMs)
  ┌───────────────────────────────┐                      ┌───────────────────────────┐
  │ 1011 0110 1101 0011 1110 1001 │    about 280 GB/s    │ FP4 ─▶ f16 in registers   │
  │ 0101 1100 0111 1010 0001 1101 │ ═══════════════════▶ │ tensor cores multiply     │──▶ 1 to 32 tokens
  │ 1110 0011 1001 0110 1011 0100 │   every byte read    │ the last token + drafts   │    per pass
  └───────────────────────────────┘   once per pass      └───────────────────────────┘
   a few GB of active weights
```

So the speed comes down to three things:

- **Stream without pauses.** Nibbler's kernels start streaming their weights while the kernel before them is still
  finishing, and decode the 4-bit values in registers on the way to the tensor cores. A decode round has no idle
  gaps between its kernels.
- **Read fewer bytes.** The experts ship in 4 bits (a *nibble* per weight) and stay that way. The other layers ship
  in 16 bits (a whole family of four nibbles per weight); Nibbler puts them on a diet of 4 or 8 bits wherever the
  quality gate allows it.
- **Get more tokens out of each pass.** One read of the weights serves every row of a pass (more rows only touch more
  experts), so every pass checks the last token together with up to 31 drafted guesses, and keeps all the guesses
  that were right.
  On new code a pass of about 18 ms keeps about 4 tokens: some 230-260 tok/s. When the answer copies the prompt
  (rewrites, edits), it keeps many more: 520-830 tok/s, and up to 1,250 with wide copy rounds (an option: once a
  copy is confirmed, a pass checks up to 128 drafted tokens instead of 32).

The engine is designed by this byte budget (4.84 GiB per token, read at a measured 272-297 GB/s): every decision
either removes bytes or hides the time that is not spent reading them. `docs/design/00-architecture.md` holds the
model and every decision with its measurement.

### The techniques

```
                 ┌──────────── one decode round = one CUDA graph ─────────────┐
 last token ───▶ │ 40 layers ──▶ output head ──▶ accept ──▶ commit            │──▶ 1 to 32 tokens
 + drafts        │     │                           │                          │
                 │     └──▶ taps ──▶ DFlash 2 ◀────┘ ──▶ next 7 drafts        │
                 └──────────── or: prompt lookup, up to 31 drafts ────────────┘
```

- **One CUDA graph per round.** Every kernel uses programmatic dependent launch: it streams its weights while the
  kernel before it finishes. The host spins on a mapped done word. Launch cost is close to zero: a graph node
  costs 0.44-0.75 µs, a plain launch 18 µs.
- **4-bit matrix products at the read ceiling.** The weights are stored in fragment order and decoded from FP4 to
  f16 in registers (`cvt.rn.f16x2.e2m1x2`), then fed to `mma.m16n8k16`. This runs at 102-104 % of the measured
  streaming rate.
- **Speculative decoding, chosen every round.** DFlash 2 drafts 7 tokens; prompt lookup drafts up to 31 tokens
  when the answer copies the prompt. A cost model learnt online picks the draft source and length that give the
  most tokens per millisecond. Sampled requests use speculative sampling.
- **Fewer bytes where the gate allows:**
  - dense layers in 4-bit with our own GPTQ-style calibration (a few sensitive matrices stay NVFP4);
  - 8-bit activations;
  - hyper-connections in E4M3;
  - an output head that screens all 248K tokens in NVFP4 and computes the top 128 exactly.
- **Prompt reading** (prefill) in chunks of up to 8,192 rows on 8-bit weights, at about 7,600-8,400 tok/s up to
  128K tokens and 5,600 at 1M. Reads shorter
  than 4,096 tokens use the 4-bit path, so the drafter sees the same states as in decoding.
- **Several requests at once:**
  - up to 32 slots in one round (the server's default is 8);
  - prompt reading interleaved with other slots' decode rounds;
  - a conversation cache with snapshots and reference-counted KV pages, so a follow-up request reads only its new
    tokens.

## How it is measured

**The speed test.** It sends real coding-agent requests, the way an editor agent sends them:
- writing new code, rewriting a whole file, editing a file in a few places and sending it back whole, writing tests,
  and thinking before coding, each in C++, C# and JavaScript;
- reading prompts at every context length the Nibbler App offers, from 4K to 1M tokens;
- 1 to 64 requests at once.

Every request uses seed 42 with the prompt cache off, and every reading prompt starts with a fresh mark, so no
engine answers from a cache. The numbers are the server's own `timings`. "Peak" is the fastest second of writing.

**Noise is real, and treated as such:**
- the GPU's speed drifts by about 10 % between sessions;
- the same text runs about ±5 % from one run to the next, because draft choices depend on timing;
- one prompt can be 15 % faster than another.

So a change is judged only by A/B runs that alternate within one session (A B B A), never against yesterday's
number.

**Correct before fast.** Many tests check that results are *bit-identical*, so every optimization must keep the
exact same bits unless it is a declared precision change:
- a decode window against token by token;
- chunked prompt reading against reading the prompt in decode windows;
- a resumed conversation against a fresh one;
- 8 slots against 1.

The full suite has 48 test runs of about a minute each, and it runs before every merge.

**The quality gate.** Every lossy change (8-bit or 4-bit weights, 8-bit activations, approximate head) must pass
the gate in `tests/gate`. The gate replays 35 documents, 34,860 positions of chat, code, copy and agent traffic,
and compares each candidate against the engine without shortcuts (NVIDIA's checkpoint as shipped):
- KL divergence;
- top-1 agreement;
- the change in log-likelihood of the true next token, with bootstrap 95 % bounds and a budget per change and for
  all changes together.

The bounds, what the shipped set measures against them and the ideas the gate turned down:
[Fast without shrinking the model](#fast-without-shrinking-the-model).

## Requirements

Nibbler runs on the **RTX / DGX Spark** chip: Windows on the RTX Spark laptops, Linux on the DGX Spark. It has been
tested on exactly one machine, the **Surface Laptop Ultra (RTX Spark) with 128 GB**, and every number on this page
comes from it. The DGX Spark and other RTX Spark machines have the same chip and may run it too, but none of them has
been tried yet.

| Machine | 128 GB | 64 GB |
| --- | --- | --- |
| Surface Laptop Ultra (NVIDIA RTX Spark N1X) | **tested** | **run by one user** (0.4.5, small settings: below) |
| Other RTX Spark (N1X) laptops | not tested | not tested, could work |
| NVIDIA DGX Spark (GB10) | **run by three users** (the Linux version, [docs/linux.md](docs/linux.md)); the 0.4.7 package as downloaded on the stock driver 580: every check passed (one GB10, [issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6)); more reports welcome: [test page](docs/linux-spark-tests.md) | - |

**What every machine needs:**
- **Windows 11 on Arm, or DGX OS on the DGX Spark.** Nibbler is a Windows program (Win32 API, MSVC Arm64) with a Linux
  version of the same server (GCC, aarch64). The Linux version is built and tested in WSL 2 on the laptop and has not
  been run on a DGX Spark: [docs/linux.md](docs/linux.md). The points below describe Windows; on Linux there is no GPU
  memory share to set.
- **The N1X or GB10 chip:** the Blackwell GPU with compute capability 12.1 (sm_121a) and 48 SMs. The kernels are
  written for exactly this GPU, with no fallbacks for any other.
- **At least 32 GB of GPU memory.** On these machines the GPU's memory is a share of the main memory, set in
  *NVIDIA app → System → Advanced → GPU memory* (then restart). The server holds about 29 GB of it while it runs.
  A larger share gives the conversation cache more room: 4 GB with a 32 GB share, 16 GB with 64 GB. Images add
  about 1.6 GB (the vision tower 1.1 GB, its picture cache 0.5 GB); `nibbler.exe --no-vision` leaves them out. With
  a 32 GB share the conversation cache makes room for them: it shrinks to 3.7 GB.
- **128 GB of memory** in all, the GPU's share included. Besides its GPU memory the server holds about 23 GB of
  pinned Windows memory for parts of the model and its caches.
- **Not too large a share either.** That pinned memory has to fit what Windows keeps, and the part of it the GPU can
  map ("shared GPU memory" in Task Manager, a fixed fraction of Windows' memory, half on some machines). On a 128 GB
  machine with a 96 GB share Windows has about 30 GB, and the model does not load; up to about 80 GB works there.
  The server says so at start, with the largest share for the machine; `nibbler.exe --plan` prints what a start
  would take without starting, and the installer and the Nibbler app's setup check it. The NVIDIA app's slider and
  the share Windows applies can differ: Task Manager → Performance → GPU shows the dedicated GPU memory Windows
  applied.
- **64 GB: experimental, run by one user** (a Surface Laptop Ultra with 64 GB, server 0.4.5). Windows lets the GPU
  map only about half of its RAM there, too little for the 20 GB of tables the server pins, so the default start does
  not fit. `--tables-gpu` (settings.json `"tablesGpu": true`) puts the tables into the GPU share instead, which then
  has to be 48 GB, the most the NVIDIA app sets on a 64 GB machine. The user's start: `--tables-gpu --ctx 81920
  --slots 1 --kv8 --kv-gib 1 --prompt-chunk 4096 --snapshots 8 --image-cache-mib 32` (pictures with a small cache;
  `--no-vision` instead leaves more room), writing 140-200 tok/s, reading over 5,800 tok/s; and a large pagefile
  (64 GB and more), since Windows keeps only ~15 GB of RAM. An earlier try ran out of memory building the CUDA graphs:
  one kernel made the driver set aside 0.87 GB more than planned, and the plan did not count the graphs. Both are fixed
  since 2026-12-20 (the graphs take 0.1 GB at such a start instead of 1 GB, and `--plan` counts them and 1 GB of
  headroom for the driver), tested on the 128 GB laptop with its share held down to look like a 48 GB one, not yet on
  a 64 GB machine. The installer checks for 128 GB; `Install Nibbler.cmd -MinRamGB 60` lets a 64 GB machine through.
  What every option costs, and the 64 GB settings: [docs/memory.md](docs/memory.md).
- **NVIDIA driver 616.41** or newer (on the DGX Spark: 580 or newer, for CUDA 13.0; DGX OS 7 ships it).
- **50 GB of free disk space**, and the internet for the 45 GB model download.

## Install

### The easy way: the Nibbler App (optional)

The [Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App) is a small app that lives in the tray (Windows; since
App 0.3.3 also Linux arm64, where it installs the server's Linux version).
Its setup checks the PC, installs the latest server release and downloads the model. Then it loads and unloads
the model with one click, shows the live speed and the experts each token goes through, puts every server setting in
a form and has a built-in benchmark. It installs into the same folder and layout as the zip below, so either can
update or repair what the other installed.

### Windows: the zip

The server runs without the app. Download `Nibbler-<version>-win-arm64.zip` from the
[releases](https://github.com/HelgeMagnusKeck/Nibbler/releases), unpack it and double-click
**`Install Nibbler.cmd`**.
- It checks the PC first and says how to fix anything that is missing. A GPU share too large for the memory it
  leaves Windows is a warning with the largest share that fits (the server's own rule), not a stop; once the model is
  in place, the installed `nibbler.exe --plan` checks again with the settings.
- It copies Nibbler to `%LOCALAPPDATA%\Nibbler` (no admin rights needed).
- It downloads the model files from Hugging Face, at the exact versions Nibbler was tested with, and checks every
  file by its SHA-256. The checkpoint and the drafter come from their original repositories, Nibbler's 4-bit dense
  layers from [their own](https://huggingface.co/HelgeKeck/Qwen4-35B-A3B-NVFP4-Nibbler).
- It offers two checkpoints, NVIDIA's by default ([The model files](#the-model-files)).
- Downloads run through Windows BITS: a download that stops resumes when you run the installer again.
- Running it again repairs or updates an installation and keeps model files that are already right.

### Linux (DGX Spark)

Run by three DGX Spark owners so far (0.4.5, below); [please test it](docs/linux-spark-tests.md) if you can.

**The driver: stock DGX OS 7 is enough.** Since 0.4.6 Nibbler for Linux is built with CUDA 13.0, which DGX OS 7's
driver 580 runs; a newer driver runs it too. No driver upgrade by hand, no change to Secure Boot. `nvidia-smi` shows
the driver and its CUDA version, and the installer checks it. 0.4.5 was built with CUDA 13.5 and refused to start on
driver 580; one owner updated the driver to R620 by hand (Secure Boot off) and it ran
([docs/linux.md](docs/linux.md#the-first-run-on-a-dgx-spark)). Another owner built 0.4.5 with CUDA 13.0 and the
compiler fix 0.4.6 carries and ran it on the stock driver 580.142: all checks passed. An owner ran the 0.4.7
package as downloaded on driver 580.142: every check of `spark-check.py` passed, C++ at 196 tok/s, reads of 4K and 32K
tokens at 6,345 and 6,364 tok/s ([issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6)).

Download `Nibbler-<version>-linux-arm64.tar.gz` from the [releases](https://github.com/HelgeMagnusKeck/Nibbler/releases),
then:

```bash
tar -xzf Nibbler-<version>-linux-arm64.tar.gz
cd Nibbler-<version>-linux-arm64
./install.sh
```

- It checks the machine first (the GPU and its driver, the memory, the disk, the libraries) and says how to fix what
  is missing.
- It installs into `~/.local/share/nibbler`, for your user: no `sudo`, nothing system-wide, no Docker.
- It downloads the same model files as the Windows installer and checks every one by its SHA-256; a download that
  stops resumes when you run it again. `--source <folder>`, `--model-dir <folder>` and `--checkpoint` work as on
  Windows.
- It writes a systemd user service and asks whether Nibbler should start with your session.
- To have that service start with the machine and keep running after you log out (lingering):
  `sudo loginctl enable-linger $USER`.

**Use:**

```bash
~/.local/share/nibbler/start-nibbler.sh             # in this terminal; Ctrl+C stops it
~/.local/share/nibbler/start-nibbler.sh --service   # in the background, as the systemd user service
~/.local/share/nibbler/stop-nibbler.sh
~/.local/share/nibbler/start-nibbler.sh --plan      # what a start would take of the memory; starts nothing
```

The server listens on `http://127.0.0.1:8085`, with the same APIs, dashboard and `settings.json` keys as on Windows.
Linux and the GPU share the DGX Spark's 128 GB, so there is no GPU memory share to set. Video needs FFmpeg on the
PATH (`sudo apt install ffmpeg`). `uninstall.sh` removes it again and asks whether to keep the model files. The
Nibbler App (0.3.3 or newer) runs on Linux arm64 too and can install the server there. Everything else, and the
differences from Windows: [docs/linux.md](docs/linux.md). Several coding agents with long conversations at once:
[docs/linux.md, "Many agents, long contexts"](docs/linux.md#many-agents-long-contexts) (`snapStride`, `snapshots`,
`kv8`, `kvGib`, `promptSliceMs`).

### After the install (Windows)

**Use:** Start Menu → Nibbler → **Start Nibbler**. The server listens on `http://127.0.0.1:8085`. Settings (port,
context, slots, LAN access, API key, cache size, images and the server's other options) are in `settings.json` in the
install folder; the comment at the top of `start-nibbler.ps1` lists every key.

**Start with Windows:** the installer asks whether Nibbler should start when you sign in (no by default;
`-Autostart` says yes without asking). Its window then opens minimized, and it holds about 29 GB of GPU memory until
you stop it. Run the installer again to change the answer.

**Offline:** `Install Nibbler.cmd -Source E:\models -Link` takes the model files from a folder or drive instead of
downloading them (`-Link` makes hard links on the same drive).

**The model in a folder of your own:** `Install Nibbler.cmd -ModelDir D:\Models\Qwen4` keeps the checkpoint (43.7 GB
of the 45) in the folder you name instead of the install folder. Files the folder already holds, a Hugging Face
download of the checkpoint for example, are checked and used where they are: nothing is copied. Missing ones are
downloaded into it, and a copy in the install folder is removed. Nothing else in your folder is deleted, and a folder
that holds other `*.safetensors` files is refused, because the server would load them too. The folder is kept in
`settings.json` (`"modelDir"`); the app's setup offers the same choice, and `-NoModelDir` goes back to the install
folder. The drafter and Nibbler's dense layers (1.5 GB) always stay in the install folder.

**Uninstall:** Start Menu → Nibbler → Uninstall Nibbler. It asks whether to keep the model files. A model folder of
your own is never touched.

### The model files

The installer and the app download the model from Hugging Face. Two checkpoints are offered, with the same 124,267
tensors:

- **NVIDIA's** ([nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4), the default), which
  NVIDIA quantized from Qwen's official Qwen4-35B-A3B with its Model Optimizer (Apache 2.0);
- **RadixArk's** ([RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)), the
  checkpoint Nibbler was built on, used until 0.3.0.

Everything outside the routed experts is the same bytes in both; they differ only in how the experts' 4-bit weights
were rounded. So the same kernels read the same bytes per token for both, and on Nibbler's quality set they score the
same within the noise (mean NLL 3.7262 vs 3.7257 nats on the prompts, 0.8689 vs 0.8691 on the answers). NVIDIA's own
evaluation puts its NVFP4 level with the BF16 model (GPQA Diamond 86.7 vs 86.5).

An installation keeps the checkpoint it has; `install.ps1 -Checkpoint nvidia|radixark` (or the app's setup) switches.

## API compatibility

Nibbler speaks the APIs that coding agents use. Point the agent's base URL at `http://127.0.0.1:8085/v1` and use the
model id `qwen4-35b-a3b-nibbler`.

| API | Routes | What works |
| --- | --- | --- |
| OpenAI Chat Completions | `/v1/chat/completions` | streaming, `tools` and `tool_choice`, `reasoning_effort`, stop strings, `logprobs` / `top_logprobs`, `seed`, sampling settings, usage in the stream, `image_url` and `video_url` parts |
| OpenAI Completions | `/v1/completions` | raw prompts, streaming |
| OpenAI Responses | `/v1/responses` | stateless: input items, `input_image`, function and custom tools, `reasoning.effort`, encrypted reasoning; no `previous_response_id` |
| Anthropic Messages | `/v1/messages`, `/v1/messages/count_tokens` | text, `image` (base64 or url source), thinking, `tool_use` and `tool_result` blocks, `tool_choice`, `thinking` with `budget_tokens`, `stop_sequences`, typed stream events |
| llama.cpp server style | `/tokenize`, `/detokenize`, `/apply-template`, `/props`, `/slots`, `/health` | as llama-server and Basalt answer them |
| Models and metrics | `/v1/models`, `/metrics` (JSON) | |
| Nibbler's own | `/api/routes`, `/api/agents`, `/api/monitor` | each token's routed experts per layer (the model view), the agents and the requests as they stream (the dashboard) |

**The prompt cache** is on unless a request says otherwise. `"cache_prompt": false` (llama.cpp's field) reads that
request's whole prompt cold, pictures included, and keeps nothing of it, so timing runs do not push real conversations
out of the cache (servers up to 0.4.6 accepted it and ignored it). Send `"cache_salt": "<string>"` (vLLM's name) in a
chat, completions, Messages or Responses body to keep requests apart: only requests with the same salt share cached
prompts. A user's id as the salt keeps users apart; a fresh random salt per request also gives cold reads on servers
that ignore `cache_prompt`.

**Not supported:** JSON mode and structured output (`response_format`), `logit_bias`, embeddings, audio and image
generation. Requests for them get a clear error, not a wrong answer.

How pictures and videos are sent: [Pictures and video](#pictures-and-video).

## Pictures and video

Pictures (JPEG, PNG, BMP, GIF and more) work in all three chat APIs; video works when FFmpeg is on the PATH. The
model's vision tower reads a 1024 x 1024 picture in about 0.1 s and a 2048 x 2048 one in 0.75 s, and a picture sent
again comes from a cache.

Pictures and videos come inside the request, as `data:` URLs or base64, or by `http://` or `https://` URL. Nibbler
fetches a URL itself: at most 20 MB, about 10 s per wait and 20 s in all, redirects followed, through the system's
proxy settings (on Linux `http_proxy`, `https_proxy` and `no_proxy`). It keeps 64 MB of fetched pictures by URL, so an agent that sends its whole conversation every round
does not make it download a picture again, and a link that failed gives the same error for a minute without a new
try.

A tool result that holds a picture read as text (an agent's fetch tool that decodes every download as text, such as
Cline's `fetch_web_content`) gets the picture itself after it, and a note in place of the unreadable bytes.

`--no-image-fetch` (settings.json `"imageFetch": false`) turns fetching off: then URLs are refused and tool results
stay as sent. A picture larger than 4.2 megapixels is scaled down (`--image-max-pixels`), never refused.

### What image support costs

In short: text is read and written as fast as with a text-only server, and pictures take about 1.6 GB of GPU memory,
which comes out of the conversation cache when the GPU share is small.

Measured on 2026-12-11 on the Surface with a 32 GB GPU share. The server with image support ran against the
text-only server of that day in A B B A order (`batch_probe`, the same model files, the serving precision set):

| Text, no pictures | text only | with images |
| --- | --- | --- |
| writing, 1 request | 186.0 tok/s | 184.5 tok/s |
| writing, 4 at once | 353.9 tok/s | 351.1 tok/s |
| decode round at 4K context, 1 / 6 rows | 11.72 / 17.97 ms | 11.71 / 18.05 ms |
| reading 4K tokens | 5,769 tok/s | 5,899 tok/s |
| reading 32K tokens (median of 8 runs) | 5,854 tok/s | 5,829 tok/s |

The differences, -0.8 % to +2 %, are smaller than the noise. Single 32K reads spread from 5,036 to 6,272 tok/s, and
the GPU drifts about 10 % between sessions.

What costs:
- **Memory.** Pictures take about 1.6 GB of GPU memory: the vision tower 1.1 GB and the picture cache 0.5 GB. It is
  taken before the conversation cache is sized. With a 64 GB share the conversation cache keeps its 16 GB. With
  32 GB the conversation cache gives way: it shrinks below its usual 4 GB until the server fits. Measured on
  2026-12-11 (0.2.1): 3.75 GB, 185,088 tokens for all conversations together instead of 197,376. Long agent
  conversations then drop out of the cache a little sooner, and Nibbler has to read them again in full.
- **Pictures themselves.** The tower takes about 0.1 s for 1024 x 1024 and 0.75 s for 2048 x 2048, on our own
  kernels. NVIDIA's cuBLASLt was 8.6 ms faster at 1024 x 1024 and 10.4 ms at 2048 x 2048 (A B B A), but its 344 MB
  DLL made the download 245 MB instead of 8. A picture's rows then join the prompt like text: 1024 tokens for
  1024 x 1024.
- **In use** on 2026-12-11, the image server first felt slower than usual. The cause was not the image code. Both
  servers had been started with the public W4 file instead of this machine's own, which writes new code about 10 %
  slower; the text-only server was just as slow. With the own W4 file and a 64 GB share, the image server worked
  well in use. Also checked on the real server: a picture inside an Anthropic `tool_result` (a screenshot tool) and
  a short video.

## Running it from the repository

```powershell
.\build.cmd main all                         # MSVC Arm64 + CUDA 13.5 + CMake/Ninja; binaries in build\main\bin
pwsh -File tools\start-nibbler.ps1           # newest build, port 8085, 192K context, 8 slots
pwsh -File tools\stop-nibbler.ps1
```

`start-nibbler.ps1` takes these options: `-Build <name>`, `-Port`, `-Ctx`, `-Slots`, `-Listen 0.0.0.0` (for the
LAN, together with `-ApiKey`; once the server answers it also prints `From other machines: http://<address>:8085/`,
the first IPv4 address of a network adapter that is up), `-PromptK8 on|off` and `-KvGib <GiB>` (memory for the conversation cache; by default
4 to 16 GiB, whatever the GPU share has free, and less than 4 when even that does not fit), `-Models <folder>` (a
models folder such as an installation's `%LOCALAPPDATA%\Nibbler\models`), `-ModelDir <folder>` (the checkpoint's own
folder, when it is not `qwen4-nvfp4` in the models folder) and `-W4File <file>` (another dense W4 side file; an
installation reads `modelDir` and `w4File` from its settings.json, as the Nibbler app does). The model loads in about
10-15 s. `nibbler.exe` itself also takes `--no-vision`, `--image-max-pixels` (default 4,194,304),
`--image-cache-mib` (default 512) and `--no-image-fetch` (no downloads: picture URLs are refused).
`-SnapStride`, `-Snapshots` and `-PromptSliceMs` (`--prompt-slice-ms`: how long a prompt read goes on between two
rounds of the requests that are writing) are for many agents at once
([docs/linux.md](docs/linux.md#many-agents-long-contexts)); `tools\agentsbench.py` measures that case.

**Switches** (environment, read at start):

| Variable | Default | What it does |
| --- | --- | --- |
| `NIBBLER_PROMPT_K8` | `1` | Read prompt chunks with 8-bit weights. `0`: use the 4-bit weights, about 6 % slower reading. |
| `NIBBLER_PROMPT_K8_MIN` | `4096` | Reads shorter than this use the 4-bit path. `0`: 8-bit for every read. |
| `NIBBLER_HEAD_APPROX` | `128` | Top tokens the output head computes exactly after its NVFP4 screen. |
| `NIBBLER_SPEC` | sampled: `rs` | `match` gives seed-repeatable sampled text instead of speculative sampling. |
| `NIBBLER_STAGE2` | serving set | The precision groups in use. `nibbler-run` uses the serving set too; other test programs need it given explicitly. |

**Making the release zip:** `tools\release\build-release.ps1`, then `tools\release\package.ps1`.

**On Linux** (DGX OS or Ubuntu 24.04 on aarch64, g++-14, CUDA 13.0; also in WSL 2 on the laptop):

```bash
bash build.sh main all                       # GCC 14 + CUDA 13.0 + CMake/Ninja; binaries in build/main/bin
build/main/bin/nibbler --models ~/.local/share/nibbler/models --port 8085
bash tools/gpu.sh <program>                  # one GPU program at a time, like gpu.ps1
```

The release package is made by `tools/release/build-release.sh`, then `tools/release/package.sh`
([docs/linux.md](docs/linux.md)).

## Repository map

```
src/<part>/     the server, one folder per component: load, model, kern/{moe,gdn,qsa,hc,head,draft,ple,prod},
                engine (forward pass, decode round, batching, cache), chat, text, json, net, server,
                media (pictures and video in), vision (the vision tower)
tests/<part>/   test programs: each prints what it checked and exits 0 or 1, in about a minute
third_party/    the one library by others in the build: stb_image (picture decoding)
tests/gate/     the quality gate and its reference
docs/spec/      how the model works, one file per part, with formulas, tensor names and shapes
docs/design/    the architecture and the measurement behind every decision
docs/research/  decode and kernel techniques from other engines and papers
lab/            GPU micro-benchmarks: one question, one program, one number
probe/          the hardware probe
installer/      the Windows installer; installer/linux/ the Linux one
tools/          gpu.ps1 and gpu.sh (one GPU program at a time), start/stop scripts, gate and calibration tools,
                release/ (the Windows zip and the Linux tar.gz)
build.cmd, build.sh   the Windows and the Linux build
```

Platform code is a pair, `#ifdef _WIN32` and `#else`, or a `<name>_linux.cpp` beside the Windows file; small shared
Linux calls are in `src/sys/linux.h`.

`AGENTS.md` holds the house rules:
- this chip only (the N1X laptop under Windows, the DGX Spark's GB10 under Linux);
- our own code, and code by others only under a license that keeps Nibbler MIT and where it pays (today stb_image
  and FFmpeg, both for the image support, see below);
- references are read, never copied;
- one copy of every weight;
- every test about a minute at most;
- every claim measured.

## License

Nibbler's code and documentation are under the [MIT License](LICENSE). The model is not part of this repository:
the Qwen4-35B-A3B checkpoint and the DFlash 2 drafter are downloaded separately and keep their own licenses. The
test data in `tests/` holds text and numbers that the model produced (some of it through Basalt), not code.

The image support uses code by others, under licenses that let Nibbler stay MIT ([third_party](third_party/README.md)):
stb_image (MIT or public domain) is built in ([notices](installer/THIRD-PARTY-NOTICES.md)); FFmpeg, for video, is an
external program that Nibbler runs when it is on the PATH, never linked or shipped.

---

<sub>The pictures are made by code: `docs/readme/stats.py` writes the scoreboard `stats.svg`, `docs/readme/mark.py`
the title's mark `mark.svg` (the app's icon, the nibble grid), and `tools/release/make_icon.py` writes the shortcuts' icon `installer/nibbler.ico`.</sub>
