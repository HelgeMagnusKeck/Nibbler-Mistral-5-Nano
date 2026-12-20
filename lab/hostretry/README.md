# lab/hostretry

**Question** (issue #4, 2026-12-20): the server's start retry after an out-of-memory failed with "resource already
mapped (208)" from the same 19 GiB `cudaHostAlloc(Mapped | Portable)` (the n-gram table) that had failed for want of
RAM in the first try. Does a failed pinned allocation leave something behind?

**Answer:** not in any way this program could provoke. Every failure here was a clean out-of-memory, and the next
allocation, of the same size too, worked; also after `cudaDeviceReset`.

| Run (`lab_hostretry ...`, 128 GB laptop, 64 GiB share, ~51 GiB RAM free) | the try | the same size again | 4 GiB after |
| --- | --- | --- | --- |
| `90 4 reset` | out of memory (2) | - | ok |
| `40 4 reset`, `47 4` | ok | - | ok |
| `19.074 4 hold 40 reset` (59 GiB pinned at once) | ok (Windows made room) | ok | ok |
| `19.074 4 hold 55 reset` | out of memory (2) | ok | ok |

The server with its first n-gram allocation forced to fail (a 95 GiB request, a temporary change, removed) retried and
started. The 208 was seen three times, each while another server held or was still releasing its memory, so the RAM
ran out partway through pinning; making that happen on purpose would starve Windows of RAM, which was not done. The
server now reports such a retry failure with the first failure as the cause (src/engine/engine.cpp).
