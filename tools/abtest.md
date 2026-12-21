# abtest.py: a paired A/B speed test with a stopping rule

`tools/abtest.py` (docs/LEVERS.md lever 63) compares two Nibbler servers: two builds, or one build with two option
sets. Levers 3, 25 and 31 ended unresolved because an A B B A by hand could not tell 1-3 % from the noise; this tool
is stricter in four ways.

1. **A quiet machine.** It does not time while the CPU is more than 12 % busy (all cores, every process, so other
   agents' builds count) or the GPU more than 5 % busy (nvidia-smi), and logs both with the GPU's temperature at
   every leg (`--max-temp C` also waits for the GPU to cool to C degrees). The wait before a pair happens outside
   the GPU lock (`--pre-wait`, default 1,800 s), so a busy machine does not block other agents' GPU jobs; each pair
   then takes the lock for itself through `tools\gpu.ps1`. Under the lock a leg waits at most `--quiet-wait` seconds
   (default 60) and hands the lock back when the machine stays busy. The CPU load while the bursts run (this client
   and the server included) is sampled every second and logged too; a pair with a leg whose mean is above
   `--during-cpu` (default 20 %; clean legs show 5-12 %) is kept in the file but left out of the statistics, and the
   run does another. Only other processes' load decides that, never the pair's speeds (a lever that itself burns host
   CPU needs a higher limit).
2. **Pairs in random order.** A pair is one leg of A and one of B, in an order drawn at random (AB or BA). A leg
   starts the server (`--host 127.0.0.1 --port 8093 --ctx 32768 --slots 8`, then `--server-args`, then the arm's
   options), sends untimed warm-up requests (and one warm-up read with `--read`), waits for the quiet machine, sends
   `--repeats` rounds of bursts of 1, 4 and 8 requests at once (`--levels`) and an optional prompt read (`--read N`
   tokens of this repo's src/engine sources, `max_tokens` 1), and stops the server. Every request has its own coding
   task (ten built-in prompts) and a fresh random tag at the start, so no cache helps, within a leg or across pairs.
   Requests are greedy (`temperature` 0, thinking off, `--tokens` each, default 256). Both legs of a pair get the
   same prompts and tags, so their replies can be compared. `--blocks`: pairs in blocks of two in opposite orders,
   each block one unit, which cancels an edge of the first leg (heat) at twice the pairs per unit.
3. **Statistics that may stop early.** For every pair and metric, d = log(speed B / speed A), each leg's speed the
   median over its repeats (`--repeats`, default 3, so one disturbed burst does not move the leg). The metrics:
   `write1` (the server's own `predicted_per_second`), `write4` and `write8` (all tokens over the burst's wall time;
   the connections are opened before the clock starts), `read` (the server's `prompt_per_second`), `all` (the mean of
   those), and `steps`: round times from `NIBBLER_TRACE` for the 1-request bursts whose replies match, round k of A
   against round k of B (the same tokens, so the same work) as the median of log(time A / time B), or, where the
   drafts made the round counts differ by a few, the log of the two median round times; the median over the bursts. The report gives each metric's mean with a 95 % t interval, the per-pair spread, the sequential verdict,
   and the order effect (how much faster the first leg of a pair ran).
4. **Reply identity.** Every reply of A is compared with B's for the same prompt; the report counts them and shows
   the first difference. Exact levers must give 100 %.

## The stopping rule

Four test martingales, each a product over pairs of bounded bets `1 + bet * tanh(z / S)`:

| claim | z | null hypothesis it rejects |
|---|---|---|
| B FASTER | d - f | d's centre <= f (`--floor`, default 0 %) |
| B SLOWER | -d - f | d's centre >= -f |
| SAME, upper half | m - d | d's centre >= m (`--margin`, default 1 %) |
| SAME, lower half | d + m | d's centre <= -m |

S is the standard deviation of the pairs before (`--scale0`, default 3 %, for the first three), so every bet is fixed
before its pair is seen. Under the null (d symmetric about a centre at the bound: random order makes this exact for
an A/A run, since swapping the labels of a pair gives the same chances), each product is a nonnegative
supermartingale with mean 1, and Ville's inequality bounds the chance that it ever reaches E by 1/E, at whatever pair
one looks or stops. The run stops at E (`--evidence`, default 20, i.e. 20:1) for FASTER, SLOWER, or both SAME halves,
after at least `--min-pairs` (6); otherwise at `--max-pairs` (80) or the time budget (`--minutes`, default 30),
"unresolved". The bet is bounded (`--bet`, default 0.8: one pair moves a product by x1.8 at most and x0.2 at least),
so one outlier pair cannot make a claim (the A/A run below had one: -6.4 %). A test may be continued later with the
same state file (Ville's bound holds under optional continuation); `--stat` picks the metric the rule watches
(default `all`). For real effects the symmetry is an assumption, not a fact: the A/A runs and planted gains below
check that it holds well enough here.

## Usage

```
set NIBBLER_MODELS=%LOCALAPPDATA%\Nibbler\models
python -I tools\abtest.py run <state.json> --a build\x\bin\nibbler.exe [--a-args "..."] [--b build\y\bin\nibbler.exe]
       [--b-args=--no-k8-tma] --server-args "--model-dir D:\Models\nvidia-Qwen4-35B-NVFP4"
       [--levels 1,4,8] [--tokens 256] [--repeats 2] [--read 8192] [--stat all] [--minutes 30] [--max-pairs 80]
python -I tools\abtest.py run <state.json> --minutes 30      continue the same test (new pairs, same arms)
python -I tools\abtest.py report <state.json> [--plant 0.5] the result; --plant: B's speeds x (1 + p/100)
python -I tools\abtest.py simulate [--sd 2] [--gain 0,1,2,3] the rule's power on normal noise
python -I tools\abtest.py simulate --state <aa.json> --stat write1 --gain 0,0.5,1,2,3   on an A/A test's pairs
```

`run` takes the GPU lock itself, one pair per `tools\gpu.ps1` call, and never starts a pair it cannot finish in the
budget. The installed server must not run (port 8093 must be free). The servers' output goes to `<state.json>.log`.
`--levels ""` with `--read N` times reads only. Arm options that start with a dash need the `=` form
(`--a-args=--no-k8-tma`) or a space first inside the quotes (`--b-args " --no-qfuse --sel8 v1"`). `--b` defaults to
`--a` (one build, two option sets; with neither `--b` nor `--b-args`: an A/A run). A new test records each binary's
size and time and stops (exit 4) when one changes: test builds that no other task rebuilds. `simulate --state` re-draws an A/A test's pairs with random signs (exact under "no
difference") and adds a planted gain, so it shows how often and how soon the rule finds a gain of that size with the
noise measured here.

## Validation (2026-12-21)

The master tree's `build\mergecheck\bin\nibbler.exe` (built 15:27; rebuilt by the orchestrator at 19:08, used by
the evening A/A only), NVIDIA checkpoint, `--ctx 32768 --slots 8`, a busy day: two lever-62 agents took the GPU lock
between pairs and other agents built most of the time (the gate waited 0-6 minutes before most pairs; legs refused
under the lock: 3). A pair took 75-100 s of GPU time and 3-5 minutes of wall time.

**A/A** (the same build and options on both sides; levels 1 / 4 / 8, 256 tokens, 2 repeats, an 8K read per repeat).
Two tests: the afternoon (build of 15:27, 13 pairs, bet 0.5 in that run, 0.8 in the re-analysis) and the evening
(build of 19:08, 11 pairs, bet 0.8), statistics as the tool computes them now:

| metric | afternoon: B vs A [95 %] | sd/pair | evening: B vs A [95 %] | sd/pair |
|---|---|---|---|---|
| write1 | -0.01 % [-0.62, +0.61] | 1.02 % | -1.26 % [-4.67, +2.27] | 5.23 % |
| write4 | +0.15 % [-1.17, +1.48] | 2.19 % | -0.01 % [-1.67, +1.68] | 2.49 % |
| write8 | -0.26 % [-1.66, +1.15] | 2.33 % | -0.54 % [-3.42, +2.43] | 4.38 % |
| read (8K, after the bursts) | -0.93 % [-3.84, +2.07] | 4.94 % | -0.80 % [-4.03, +2.54] | 4.92 % |
| steps | -0.42 % [-1.32, +0.48] | 1.50 % | -1.22 % [-4.64, +2.32] | 5.24 % |
| all | -0.27 % [-1.57, +1.06] | 2.19 % | -0.65 % [-2.50, +1.23] | 2.79 % |

Neither test claimed a difference on any metric (the afternoon's write1 reached SAME within 1 % after 12 pairs with
bet 0.8); 364 of 364 and 308 of 308 replies identical. The noise differs by session. In the afternoon one pair was an
outlier (write4 -5.2 %, write8 -6.3 %, read -13.2 %, write1 and steps -0.2 / -0.5 %). In the evening single bursts ran
up to 25 % slow in every round while the rest of the leg did not (e.g. 73 rounds in 1,477 ms against 74 in 1,182 ms
for the same reply), with no CPU load to show for it: something else used the GPU or the memory for a second or two.
That is why a leg now takes the median of 3 repeats (both tests ran 2, where the median is the mean). The bounded bet
absorbed the outliers. The first leg of a pair ran 0.3-0.9 % faster on average, within the noise; `--blocks` cancels
it if it ever matters. CPU during the bursts, this client and the server included: 5-14 % on clean legs.

**Planted gains on the afternoon's A/A pairs** (`report --plant p`, the run's own sequence, bet 0.8): `all` claimed B
FASTER after 11 / 7 / 7 pairs for +1 / +2 / +3 %, write1 after 12 / 7 / 6, steps after - / 10 / 8; the 8K read only
at +3 % (after 10). Re-drawn 2,000 times (`simulate --state`, signs flipped at random, 80 pairs at most):

| metric (sd per pair) | A/A: false FASTER / SLOWER | +1 % found (median pairs) | +2 % | +3 % |
|---|---|---|---|---|
| all, afternoon (2.19 %) | 3.4 / 2.9 % | 96 % (18) | 100 % (9; 90 % by 16) | 100 % (7; 90 % by 11) |
| write1, afternoon (1.02 %) | 1.1 / 1.1 % | 99 % (10) | 100 % (7; 90 % by 10) | 100 % (6; 90 % by 7) |
| steps, afternoon (1.50 %) | 2.5 / 2.4 % | 98 % (11) | 100 % (7; 90 % by 12) | 100 % (6; 90 % by 9) |
| read, 8K after bursts (4.94 %) | 4.5 / 4.3 % | 34 % (28) | 92 % (23; 90 % by 54) | 100 % (13; 90 % by 30) |
| read, 16K read-only legs (2.20 %) | 4.0 / 2.8 % | 92 % (20) | 100 % (11; 90 % by 19) | 100 % (8; 90 % by 11) |
| all, evening (2.79 %) | 4.0 / 3.8 % | - | 100 % (14; 90 % by 30) | 100 % (9; 90 % by 15) |
| write1, evening (5.23 %) | 3.6 / 4.2 % | - | 59 % (29) | 95 % (23; 90 % by 53) |

False claims stay under Ville's 5 % per side everywhere. A fixed-n 95 % interval clear of 0 in 80 % of runs would
need 12 / 7 pairs (all, afternoon, +2 / +3 %), 5 / 4 (write1), 12 / 7 (16K read-only).

**A real planted loss** (exact switches, so the replies must match): A `--no-k8-tma --no-qfuse --hc2-level 2 --sel8
v1`, B the defaults, read-only legs (`--levels "" --read 16384 --repeats 4 --gap 2 --stat read`): B FASTER after 6
pairs (the minimum), +9.18 % [+6.51, +11.92] %, 7,649 -> 8,349 tok/s, sd 2.36 % per pair, 24 of 24 replies identical.
That run predates `--during-cpu` and the median: under both, one pair (a leg at 28 % CPU) is left out: 5 pairs,
+9.18 % [+5.40, +13.08], evidence 18:1, one pair short of the stop.

**A small real loss**: A `--no-k8-tma` (src/server/README.md: "reads +1 %"), B the defaults, the same read-only
legs: B FASTER after 12 good pairs as the run computed it (mean of the 4 reads per leg: +1.65 % [+0.35, +2.96] %,
8,209 -> 8,345 tok/s, sd 2.01 %), after 11 with the median of the 4 (+1.91 % [+0.50, +3.35] %, sd 2.20 %), 48 of 48
replies identical. 15 pairs ran; 3 were left out because a build ran during one leg (CPU 56-83 % during the bursts;
those legs read 3.7-6.1 % slower). With them kept the rule had not stopped by pair 14. The evidence over the good
pairs (mean form): 1.3 after 6, 5.8 after 9, 17 after 11, 31 after 12. On the quiet stretch of the evening (pairs 5-14, CPU 2-7 %
before timing) every pair but one read +1.1 to +4.8 %.

**A build changed under the test.** During the last pair the orchestrator rebuilt the binary under test
(build\mergecheck, rewritten at 19:08; the build's load was what left the pair out). Since then a test records each
arm's size and time and stops (exit 4) when either changes: test builds that no other task rebuilds.

**How many pairs.** A +2-3 % on writing needs ~7-9 pairs on a quiet afternoon (90 % of runs by 10-16), ~12-25
minutes of GPU, and 9-14 (by 15-30) in the noisier evening on `all`; on reads from read-only legs 8-11 pairs (by
11-19). +1 % needs 10-18 pairs on writing; on reads `--no-k8-tma`'s +1.65 % took
12 good pairs, and +1 % would take ~25-60. Slipstream's figure, ~80 paired bursts for +2-3 %, is for single bursts;
here a pair aggregates 2 x (1 + 4 + 8) requests and the server's own clock, so the per-pair spread is 1.0 % (write1)
to 2.2 % (all). On a busy machine the wall time is what costs: 3-5 minutes per pair while other agents built.
