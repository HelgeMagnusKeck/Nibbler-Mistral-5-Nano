# lab/l2req - what a request for data that lies in L2 costs one SM

**Question.** The hc chunk kernels (`src/kern/hc/chunk.cu`) stage their rows per tile in thousands of 8- and 16-byte
requests, and a third of their time is "load issue" and waits. Is that time bound by the number of requests or by the
bytes, and is there a mechanism that moves L2-resident bytes faster: cp.async, register loads, bulk copies (TMA), and
the same for stores?

**Answer in one line.** By the bytes: every load mechanism with pieces of 8 bytes and more ends at the same 39 GB/s
per SM (1.85 TB/s with all 48 SMs; 47 GB/s per SM when only 12 load, so the limit is L2's, not the SM's), stores at
half of it (21 GB/s per SM), 16-byte register loads at 20 GB/s, bulk copies of pieces under 512 bytes far below
(96 B: 6.5 GB/s). No mechanism is faster than cp.async of 16 bytes; what a bulk copy buys is that it does not hold a
warp while it runs.

Build `build.cmd <name> lab/l2req`, run `pwsh -File tools\gpu.ps1 build\<name>\bin\l2req.exe [CTAs]` (seconds). 48 CTAs
(one per SM, 384 threads) each move their own 128 KB of an L2-resident buffer again and again; the number is bytes
over wall time, best of the repeats.

## Measured (2026-12-18, GPU at 2.3-2.45 GHz)

| mechanism, piece | GB/s per SM, 48 SMs | all SMs |
|---|---|---|
| load cp.async 16 B | 38.6 | 1,852 |
| load cp.async 8 B | 39.0 | 1,870 |
| load ld.cg 16 B into registers | 20.0 | 960 |
| load ld.cg 32 B into registers | 38.6 | 1,852 |
| load TMA 96 B | 6.5 | 310 |
| load TMA 512 B | 27.1 | 1,300 |
| load TMA 4 KB | 38.9 | 1,870 |
| load TMA 32 KB | 39.7 | 1,900 |
| store st 8 / 16 / 32 B | 21.2 / 20.6 / 20.5 | about 1,000 |
| store TMA 96 B / 4 KB | 23.1 / 20.5 | about 1,000 |

A second run with the GPU in its slow clock state (other jobs had heated it; the clock moved between about 1.6
and 2.45 GHz that day): loads 28.8-29.1,
stores 18.3-19.0 GB/s per SM with 48 CTAs; a TMA load and a TMA store at once 30.5 in all, register load + store 30.0
in all. With 12 CTAs: loads 45-47, stores 37-38, both at once 62-64 GB/s per SM. So one SM alone can take more, and
the 48 together are held by L2 (about 1.4-1.9 TB/s of loads, about 1 TB/s of stores, depending on the clock).

## What follows for the kernels

- The chunk path's staging is at this bound already where it uses cp.async (down's W and xg tiles, up's lo rows):
  bytes over time gives 30-39 GB/s per SM. Fewer bytes help, other request sizes do not.
- Register loads of 16 bytes (`prep`'s y, R, gain, inject weights; `prep2`'s rows) run at half the rate: the
  remaining gain in prep is a bulk copy of the row into shared memory (a piece of 4 KB and more), not built.
- Stores cost twice what loads cost per byte. `up` storing R' (16 KB per row with BF16 streams) next to its loads
  was the slow mixed state: folding once in prep and storing R' there removed it (`Read::hc2`, src/kern/hc README).
- A cp.async or a plain store holds the issuing warp until L2 took the request; a bulk copy does not. Only a kernel
  with other work for that warp gains from it.

## Rejected

- Bulk copies of a row's 96-byte pieces (the natural piece of up's lo tile): 6.5 GB/s, six times slower than
  cp.async. Pieces must be 512 bytes and more, which needs another layout of the staged data.
