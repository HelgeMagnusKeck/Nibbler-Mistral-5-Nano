# lab/mx8 - the dense prompt products on block-scaled MXFP8 mma (item D3)

Question: are the K8 chunk products faster as `mma ... kind::mxf8f6f4.block_scale` (E4M3 x E4M3, a UE8M0 scale per
32 values) than as today's int8 D2 tiles, at a quality the gate accepts?

Answer (2026-12-16): the quality step failed first, so the speed question was not built. tests/gate/README.md "D3
again": the emulated form (E4M3 rows and E4M3 weights per 32) gives forced KLD 0.0249 (95 % 0.0289) and p99 0.254
against S's 0.0185 (0.0221) and 0.182; the cumulative p99 bound is 0.2.

- `mx8_fakecheck`: the gate emulation's two product paths (BF16 tiles, K8 tiles) on emulated rows (copy, i8g32,
  mx8) against a host product of the same values, 2048 x 2048, 512 rows. Exit 1 above 1e-3 relative RMS.
  2026-12-16: 2.6e-7 (copy), 7e-8 / 4e-8 (i8g32), 9e-8 / 6e-8 (mx8); row error against the bf16 rows 1.33 % (i8g32)
  and 2.67 % (mx8) on N(0, 1) rows with every 97th value x8. PASS.

Build: `build.cmd <name> src/kern/prod+lab/mx8 mx8_fakecheck`.
