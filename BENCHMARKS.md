# Benchmarks

The full numbers behind the [README's Speed section](README.md#speed), measured on one machine: the Surface Laptop
Ultra with the NVIDIA RTX Spark N1X (128 GB, 64 GB of it given to the GPU), Windows 11 on Arm, with nothing else
running. Every engine runs the same model, Qwen4-35B-A3B with its experts in NVIDIA's 4-bit NVFP4, and the same tests.
All speeds are tokens per second. How close each engine's output is to Qwen's original BF16 model (KL divergence,
same top token, perplexity): [Accuracy against the original BF16 model](README.md#accuracy-against-the-original-bf16-model).

## The tests

The Nibbler App's benchmark (its *Benchmark* page) sends real coding-agent requests:

- **Writing:** new code, rewriting a whole file, an agent's edit (a few changes, then the whole file back), writing
  tests for code it was given, and thinking before coding, each in C++, C# and JavaScript (15 tests);
- **Prefill (reading the prompt):** a prompt of source code at every context length the app offers (97 % of 4K, 8K, 16K, 32K, 64K, 128K,
  192K, 256K, 512K and 1M tokens), then a one-word answer;
- **At once:** the C# new-code request sent 1, 2, 4 and 8 times at the same moment.

**Prose** (not code) is a second test by script, [`tools/prosebench.py`](tools/prosebench.py), with the app's request
body and thinking off: a short story, an essay, an explanation for a 14-year-old and a letter (about 400-800 words
each), a passage rewritten in the present tense and the same passage translated into German.

Every request uses seed 42 with the prompt cache off, and every reading prompt starts with a fresh mark, so no engine
answers from a cache. The speeds are each server's own timings where it reports them. "Average" is the mean of the 15
writing tests' speeds; "peak" is the fastest test. How the numbers are judged (noise, A B B A runs):
[How it is measured](README.md#how-it-is-measured).

## Nibbler 0.4.2: writing code

2026-12-17, server 0.4.2 (commit 37437a8), the user's run of the Nibbler App's benchmark.

```
Nibbler 0.4.2, the 15 writing tests       (█ = 20 tok/s)
  C++ new code          ███████████ 224
  C# new code           █████████████ 257
  JS new code           █████████████ 254
  C++ rewrite file      ██████████████████████████████████████████████████████████████ 1,249
  C# rewrite file       ████████████████████████████ 563
  JS rewrite file       ██████████████████████████████ 603
  C++ code edit         █████████████████████████████ 575
  C# code edit          ███████████████████████████ 543
  JS code edit          ████████████████████████████ 560
  C++ write tests       ████████████ 235
  C# write tests        ██████████████ 287
  JS write tests        ██████████████ 289
  C++ think, then code  █████████ 176
  C# think, then code   █████████ 174
  JS think, then code   █████████ 182
```

- **Mean of the 15 speeds: 411.4.** All 28,757 tokens over their 112.6 s of writing: 255. Peak: **1,249.1**, rewriting a whole C++ file.
- **Settings:** 128K context, 4 slots, the 8-bit prompt path (chunks of 16,384 tokens) with the chunked GDN scan and
  the two-term 4-bit experts (on by default since 0.4.2), wide copy rounds at 128 rows, the 16-bit index copy
  (Key16). Rewrites and edits gain from wide copy rounds; the other tests never take a wide pass.
- **Drafts taken:** 59-88 % on rewrites and edits, 61-81 % on new code and tests, 47-50 % on the think tests.

## Nibbler 0.4.3: prefill

Prefill is reading the prompt before the first token is written: an agent's whole conversation, a file, a long
document. 2026-12-19, what became server 0.4.3 (commit aad6926: 0.4.2 plus `--prompt-hc2`, the faster
hyper-connection kernels for prompt chunks, an option new in 0.4.3), the user's run of the Nibbler App's benchmark.

```
Nibbler 0.4.3, prefill: reading a prompt of source code     (█ = 200 tok/s)
  4K tokens    ███████████████████████████████████████ 7,889
  8K tokens    █████████████████████████████████████████ 8,246
  16K tokens   ██████████████████████████████████████████ 8,382
  32K tokens   █████████████████████████████████████████ 8,298
  64K tokens   █████████████████████████████████████████ 8,139
  128K tokens  ██████████████████████████████████████ 7,614
  192K tokens  ████████████████████████████████████ 7,179
  256K tokens  ██████████████████████████████████ 6,852
  512K tokens  ████████████████████████████████ 6,359
  1M tokens    ████████████████████████████ 5,582
```

- **Mean of the 10 reads: 7,454.** Fastest: **8,382** on the 16K prompt. A 1M-token prompt (982,090 tokens) is read
  in 176.0 s, 5,582 tokens a second.
- **Settings:** 1M context, 8 slots, the 8-bit conversation cache (kv8), the 8-bit prompt path for every prompt
  (chunks of 16,384 tokens) with its options (16-bit streams, the faster hyper-connection kernels, the chunked GDN
  scan, the two-term 4-bit experts, 16-bit attention), wide copy rounds at 128, Key16, a snapshot every 8,192 tokens.
- **Against the run of 2026-12-17** (server 0.4.2, commit 37437a8, the same settings with 4 slots and without the
  faster hyper-connection kernels: 7,688 / 8,020 / 8,047 / 7,867 / 7,783 / 7,247 / 6,618 / 6,242 / 5,875 / 5,093,
  mean 7,048; the 1M prompt in 192.9 s): 2.6 to 9.8 % faster, 5.8 % in the mean. The new kernels alone are worth 2.5
  to 4.6 % (8K to 128K prompts, both forms in one session in the order off, on, on, off); the rest is the difference
  between two sessions.

## Nibbler 0.4.2: several requests at once

The C# new-code request sent 1, 2, 4 and 8 times at the same moment, as an agent with helpers sends them. 2026-12-17,
server 0.4.2 (commit 37437a8), the user's run of the Nibbler App's benchmark, with the prefill settings above
without the faster hyper-connection kernels (they are newer, and they change reading only).

```
Nibbler 0.4.2, the same request sent N times at once        (█ = 20 tok/s)
  1 at once  █████████████ 262                    ~264 tok/s each
  2 at once  █████████████████████ 419            ~210 tok/s each
  4 at once  ███████████████████████ 466          ~121 tok/s each
  8 at once  █████████████████████████████ 572    ~76 tok/s each
```

- **All requests together:** 262 with 1, 419 with 2, 466 with 4, 572 with 8 (peak 662). Each of 8 writes 75.6 tok/s.

## Nibbler 0.4.2: prose

Writing text that is not code, one request at a time, thinking off, with [`tools/prosebench.py`](tools/prosebench.py).
2026-12-17, server 0.4.2 with the same settings as the requests at once, two runs.

```
Nibbler 0.4.2, the 6 prose tests, mean of 2 runs    (█ = 10 tok/s)
                                                              run 1 / 2   tokens          drafts taken
  Short story          ██████████████ 139                     140 / 137   1,189 / 1,175   47 / 37 %
  Essay                ██████████████ 139                     135 / 143   1,041 / 928     43 / 43 %
  Explain a fridge     ███████████████ 146                    147 / 145   738 / 741       38 / 40 %
  Letter               ████████████████ 160                   150 / 169   507 / 474       41 / 44 %
  Rewrite, present     █████████████████████████████████ 334  331 / 338   312 / 312       73 / 76 %
  Translate to German  █████████████ 128                      129 / 126   387 / 392       34 / 35 %
  Mean of the 6        █████████████████ 174                  172 / 176
```

- **Mean of the 6 speeds: 174.2.** All tokens over their writing time: 147.6 (146.2 and 149.1). Speeds from the
  server's own timings. No answer reached its limit (800 tokens for the letter, 1,000 for the explanation, 1,200 for
  the others); the longest, the story, took 8.6 s.
- **Free prose runs at 128-160 tok/s,** slower than new code (224-264): the DFlash 2 drafter guesses fewer of the next
  words in prose (34-47 % of its drafts taken). The rewrite copies most of the passage, so most drafts are taken
  (73-76 %) and it runs at 334 tok/s.
- **The answers differ from run to run** (sampled at temperature 1), so their lengths do too. Three earlier runs the
  same day were within 6 % of these means on every test but one, where the rewrite ran on to its limit (1,200 tokens,
  270 tok/s).

In the charts below, Nibbler's numbers are these runs.

## Against Basalt 0.8.0 and llama.cpp b13358

"Nibbler RTX Spark" is Nibbler on the Surface Laptop Ultra under Windows, the machine of every number here. "Nibbler DGX Spark" is the Linux version on the NVIDIA DGX Spark: not measured yet, so its rows say 0 ([please test it](docs/linux-spark-tests.md)).

2026-12-17. The app's tests sent by a script ([`tools/appbench.py`](tools/appbench.py): the same prompts, request body and figures as the app),
one test after another, each engine alone on the GPU.

- **Basalt 0.8.0:** its own pack of RadixArk's NVFP4 checkpoint with the DFlash 2 drafter, 1M context, 8 requests at
  once, 8-bit conversation cache.
- **llama.cpp b13358:** NVIDIA's NVFP4 checkpoint converted to GGUF (the experts in its NVFP4 type, the rest BF16),
  the DFlash 2 drafter with 4 tokens, 256K context, its default 4 slots. With the drafter it does not start at 512K or
  more in a 64 GB GPU share, so the 512K read ran without it; the 1M read ran out of GPU memory.

### Writing

```
Writing, mean of the 15 tests             (█ = 10 tok/s)
  llama.cpp          ██████ 64
  Basalt             █████████████████████ 214
  Nibbler RTX Spark  █████████████████████████████████████████ 411
  Nibbler DGX Spark  0 (not measured yet)

Write new code                            (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          ██████ 57 / 58 / 58
  Basalt             ███████████████▒▒ 149 / 151 / 166
  Nibbler RTX Spark  ██████████████████████▒▒▒▒ 224 / 257 / 254
  Nibbler DGX Spark  0 (not measured yet)

Rewrite a whole file                      (█ = 20 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          ████ 81 / 74 / 77
  Basalt             ███████████████▒▒▒ 358 / 291 / 304
  Nibbler RTX Spark  ████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 1,249 / 563 / 603
  Nibbler DGX Spark  0 (not measured yet)

Edit a file as an agent does              (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          ████████ 81 / 78 / 77
  Basalt             ████████████████████████████▒▒▒ 314 / 284 / 287
  Nibbler RTX Spark  ██████████████████████████████████████████████████████▒▒▒▒ 575 / 543 / 560
  Nibbler DGX Spark  0 (not measured yet)

Write tests                               (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          █████▒▒ 51 / 66 / 61
  Basalt             ████████████████▒▒▒▒▒ 161 / 206 / 204
  Nibbler RTX Spark  ███████████████████████▒▒▒▒▒▒ 235 / 287 / 289
  Nibbler DGX Spark  0 (not measured yet)

Think, then code                          (█ = 10 tok/s, ▒ = spread over C++ / C# / JS)
  llama.cpp          █████ 51 / 50 / 46
  Basalt             ██████████▒▒ 119 / 99 / 110
  Nibbler RTX Spark  █████████████████▒ 176 / 174 / 182
  Nibbler DGX Spark  0 (not measured yet)
```

All tokens over their writing time: Nibbler 255, Basalt 152, llama.cpp 57.

### Prose

Writing text that is not code, with [`tools/prosebench.py`](tools/prosebench.py). 2026-12-17, the same session for
all three engines and the settings above (Nibbler 0.4.2 with the settings of its prose run); each number is
the mean of two runs.

```
Prose, mean of the 6 tests                (█ = 5 tok/s)
  llama.cpp          ██████████ 48
  Basalt             █████████████████████ 103
  Nibbler RTX Spark  ███████████████████████████████████ 174
  Nibbler DGX Spark  0 (not measured yet)

Prose, each test                          (█ = 5 tok/s)
  Short story, ~800 words
    llama.cpp          ████████ 40
    Basalt             █████████████████ 83
    Nibbler RTX Spark  ████████████████████████████ 139
    Nibbler DGX Spark  0 (not measured yet)
  Essay, ~800 words
    llama.cpp          █████████ 43
    Basalt             █████████████████ 86
    Nibbler RTX Spark  ████████████████████████████ 139
    Nibbler DGX Spark  0 (not measured yet)
  Explain a fridge to a 14-year-old
    llama.cpp          ████████ 42
    Basalt             ██████████████████ 91
    Nibbler RTX Spark  █████████████████████████████ 146
    Nibbler DGX Spark  0 (not measured yet)
  Letter to a landlord
    llama.cpp          ██████████ 48
    Basalt             ██████████████████ 91
    Nibbler RTX Spark  ████████████████████████████████ 160
    Nibbler DGX Spark  0 (not measured yet)
  Rewrite a passage in the present tense
    llama.cpp          ███████████████ 76
    Basalt             ██████████████████████████████████████ 189
    Nibbler RTX Spark  ███████████████████████████████████████████████████████████████████ 334
    Nibbler DGX Spark  0 (not measured yet)
  Translate a passage into German
    llama.cpp          ████████ 41
    Basalt             ███████████████ 77
    Nibbler RTX Spark  ██████████████████████████ 128
    Nibbler DGX Spark  0 (not measured yet)
```

- **All tokens over their writing time:** Nibbler 148, Basalt 89, llama.cpp 44.
- **Prose is slower than code for every engine:** the drafter guesses fewer of the next words. Nibbler's drafts were
  taken 34-43 % of the time on free prose (74 % on the rewrite), Basalt's 40-54 % (73 %), llama.cpp's 16-24 % (54 %).
  Nibbler is still 1.6 to 1.8 times as fast as Basalt in every test and 3.1 to 4.4 times as fast as llama.cpp.
- **Run to run:** the two runs of a test differed by up to 13 % (Nibbler's letter, 150 and 169), except Basalt's
  rewrite, 226 and 152. The answers differ from run to run (sampled at temperature 1), and so does their length.

### Prefill (reading the prompt)

Nibbler's numbers are its run of 2026-12-19 above; Basalt's and llama.cpp's are of 2026-12-17.

```
Prefill: reading a prompt of source code  (█ = 200 tok/s)
  4K
    llama.cpp          ████████████ 2,444
    Basalt             ██████████████████████████████████████ 7,571
    Nibbler RTX Spark  ███████████████████████████████████████ 7,889
    Nibbler DGX Spark  0 (not measured yet)
  8K
    llama.cpp          ████████████ 2,408
    Basalt             ██████████████████████████████████████████ 8,348
    Nibbler RTX Spark  █████████████████████████████████████████ 8,246
    Nibbler DGX Spark  0 (not measured yet)
  16K
    llama.cpp          █████████████ 2,584
    Basalt             █████████████████████████████████████ 7,426
    Nibbler RTX Spark  ██████████████████████████████████████████ 8,382
    Nibbler DGX Spark  0 (not measured yet)
  32K
    llama.cpp          █████████████ 2,547
    Basalt             ████████████████████████████████████ 7,198
    Nibbler RTX Spark  █████████████████████████████████████████ 8,298
    Nibbler DGX Spark  0 (not measured yet)
  64K
    llama.cpp          ████████████ 2,498
    Basalt             ███████████████████████████████████████ 7,764
    Nibbler RTX Spark  █████████████████████████████████████████ 8,139
    Nibbler DGX Spark  0 (not measured yet)
  128K
    llama.cpp          ███████████ 2,279
    Basalt             █████████████████████████████████████ 7,301
    Nibbler RTX Spark  ██████████████████████████████████████ 7,614
    Nibbler DGX Spark  0 (not measured yet)
  192K
    llama.cpp          ███████████ 2,199
    Basalt             ███████████████████████████████████ 6,988
    Nibbler RTX Spark  ████████████████████████████████████ 7,179
    Nibbler DGX Spark  0 (not measured yet)
  256K
    llama.cpp          ██████████ 2,000
    Basalt             █████████████████████████████████ 6,665
    Nibbler RTX Spark  ██████████████████████████████████ 6,852
    Nibbler DGX Spark  0 (not measured yet)
  512K
    llama.cpp          ████████ 1,623 (no drafter)
    Basalt             ███████████████████████████ 5,469
    Nibbler RTX Spark  ████████████████████████████████ 6,359
    Nibbler DGX Spark  0 (not measured yet)
  1M
    llama.cpp          out of GPU memory
    Basalt             ████████████████████ 4,051
    Nibbler RTX Spark  ████████████████████████████ 5,582
    Nibbler DGX Spark  0 (not measured yet)
```

### Requests at once

```
The same request sent N times at once, all tokens together  (█ = 20 tok/s)
  1 at once
    llama.cpp          ██ 49                                ~56 tok/s each
    Basalt             ████████ 155                         ~159 tok/s each
    Nibbler RTX Spark  █████████████ 262                    ~264 tok/s each
    Nibbler DGX Spark  0 (not measured yet)
  2 at once
    llama.cpp          ████ 89                              ~47 tok/s each
    Basalt             █████████████ 257                    ~129 tok/s each
    Nibbler RTX Spark  █████████████████████ 419            ~210 tok/s each
    Nibbler DGX Spark  0 (not measured yet)
  4 at once
    llama.cpp          ███████ 138                          ~36 tok/s each
    Basalt             ██████████████████ 370               ~93 tok/s each
    Nibbler RTX Spark  ███████████████████████ 466          ~121 tok/s each
    Nibbler DGX Spark  0 (not measured yet)
  8 at once
    llama.cpp          ███████ 134                          ~35 tok/s each (4 slots: the other 4 wait)
    Basalt             ████████████████████████ 481         ~61 tok/s each (8 slots)
    Nibbler RTX Spark  █████████████████████████████ 572    ~76 tok/s each (8 slots)
    Nibbler DGX Spark  0 (not measured yet)
```

The number after each bar is all requests together; "each" is what one request writes on its own, the speed
an agent's helper sees.

## In short

- **Writing:** Nibbler is faster than both in every test, 1.4 to 3.5 times as fast as Basalt and 3.4 to 15 times as
  fast as llama.cpp.
- **Prose:** Nibbler 174 tok/s on average over the 6 tests, Basalt 103, llama.cpp 48: 1.6 to 1.8 times Basalt's speed
  and 3.1 to 4.4 times llama.cpp's in every test.
- **Prefill:** Nibbler reads faster than Basalt at nine of the ten lengths: by 3 to 5 % at 4K and from 64K to 256K,
  by 13 to 16 % at 16K, 32K and 512K and by 38 % at 1M (5,582 against 4,051 tokens a second). Basalt is 1 % faster at
  8K. The two were measured two days apart, and a few percent is what a session changes. Both read about three times
  as fast as llama.cpp, which cannot hold a 1M-token prompt here.
- **Requests at once:** Nibbler writes the most at every count, 572 tok/s with 8 against Basalt's 481 and llama.cpp's
  134.
