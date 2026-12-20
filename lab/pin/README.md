# lab/pin

**Question.** On Linux, how fast can ~20 GiB of host memory the GPU reads (the n-gram table and the embedding) be
pinned, and does the way it is pinned change how fast the GPU reads it afterwards? Issues #6/#7: on a DGX Spark one
`cudaHostAlloc` of the 20.3 GiB took about 6.5 s of a 9.9 s load (~3.1 GiB/s).

**Answer (WSL 2 on the laptop; not yet measured on a DGX Spark).** Anonymous memory (`mmap`) whose pages 16 threads
fault in, then one `cudaHostRegister(Mapped | Portable)`, pins 20 GiB in 1.7-1.9 s against 7.0-10.0 s for one
`cudaHostAlloc` (A B B A in one session), and in 1.0-1.2 s with transparent huge pages. Both vary with how much
memory the VM holds already. The GPU reads the registered memory as fast as `cudaHostAlloc`'s (random 128-byte rows
and streaming the same). Several `cudaHostAlloc` calls on several threads pin faster than one
(8 GiB: 5.6 s on 8 threads against 10.7 s), but the pieces are not one block, and the server needs one.
`cudaHostAlloc` on a helper thread stops every CUDA call of the process until it returns (as on Windows);
`cudaHostRegister` on a helper blocks them only for the register call itself, not while the pages are faulted in.

Build and run (Linux only; each run one process, through the GPU lock):

```
build.sh sl2 lab/pin
pwsh -File tools\gpu.ps1 -TimeoutSec 120 tools\wslgpu.cmd <bin>/lab_pin alloc <GiB> [pieces] [threads]
pwsh -File tools\gpu.ps1 -TimeoutSec 120 tools\wslgpu.cmd <bin>/lab_pin reg <GiB> [fill threads] [huge 0|1] [pieces] [threads]
pwsh -File tools\gpu.ps1 -TimeoutSec 120 tools\wslgpu.cmd <bin>/lab_pin overlap <GiB> alloc|reg [fill threads]
pwsh -File tools\gpu.ps1 -TimeoutSec 120 tools\wslgpu.cmd <bin>/lab_pin pageable <GiB> [fill threads]
```

On a DGX Spark: `tools/gpu.sh build/<name>/bin/lab_pin ...` with the same arguments.

## Measured (2026-12-20, WSL 2, Ubuntu 24.04, kernel 6.18, 30 GiB VM; THP `madvise`; GPU shared with other jobs)

WSL facts: integrated 1, pageable memory access 0, `CanUseHostPointerForRegisteredMem` 0 (the device pointer of
registered memory is not its host pointer: the server's code takes both from `cudaHostGetDevicePointer`), 20 CPUs,
`ulimit -l` 64 MiB (`cudaHostRegister` of 20 GiB is not held to it).

Pinning (wall time of the calls):

| how | GiB | ms | GiB/s |
|---|---|---|---|
| `cudaHostAlloc`, 1 call | 8 | 10,677 / 1,970 | 0.75 / 4.06 |
| `cudaHostAlloc`, 8 calls on 8 threads | 8 | 5,642 | 1.42 |
| mmap + fault in, 1 thread, then register | 8 | 3,373 + 397 | 2.1 |
| mmap + fault in, 8 threads, then register | 8 | 1,062 + 332 | 5.7 |
| mmap + fault in, 16 threads, then register | 8 | 436 + 390 | 9.7 |
| mmap + fault in, 16 threads, huge pages, then register | 8 | 430 + 248 | 11.8 |
| mmap + fault in, 16 threads, then register | 20 | 1,678 + 837 | 8.0 |
| A B B A, one session: `cudaHostAlloc` | 20 | 9,984 / 7,001 | 2.00 / 2.86 |
| A B B A, one session: mmap + 16 threads + register | 20 | 863 + 868 / 910 + 943 | 11.6 / 10.8 |
| mmap + fault in, 1 thread, huge pages, then register | 20 | 5,286 + 666 | 3.4 |
| mmap + fault in, 8 threads, huge pages, then register | 20 | 359 + 713 | 18.7 |
| mmap + fault in, 16 threads, huge pages, then register | 20 | 304 + 735 | 19.2 |

GPU reads afterwards (16 random 128-byte rows per launch, graphs of 200 launches; streaming 4 GiB):

| memory | 16 rows | 256 rows | 16,384 rows | streaming GB/s |
|---|---|---|---|---|
| `cudaHostAlloc` (8 GiB, 20 GiB twice) | 14.3-19.2 us | 31.5-32.2 us | 1,685-1,718 us | 143, 158, 158 |
| registered, 4 KiB pages | 12.6-13.8 us | 31.0-31.3 us | 1,682-1,736 us | 156-161 |
| registered, huge pages | 11.1-14.8 us | 30.9-32.8 us | 1,709-1,712 us | 158-161 |

The raw read ceiling of device memory was 260-280 GB/s in every run.

Overlap (`overlap 8`: the pinning on a helper thread; this thread launches a small kernel and waits for it every 2 ms):

| helper | pin ms | loop blocks done | worst wait |
|---|---|---|---|
| `cudaHostAlloc` | 1,970 | 1 | 2,231 ms (the whole time) |
| mmap + 16 threads + `cudaHostRegister` | 300 + 401 | 128 | 730 ms (the register call) |

## Not measured here

- A DGX Spark: `cudaHostRegister` goes through the NVIDIA kernel module there (under WSL through `/dev/dxg` to the
  Windows driver), so its cost and the GPU's page size for registered memory may differ. Run `lab_pin alloc 20` and
  `lab_pin reg 20 16 0` / `lab_pin reg 20 16 1` there to see.
- `pageable`: plain memory read through ATS, without pinning. WSL has no pageable memory access, so it skips.
