# lab

GPU experiments that decide the engine's design. One question, one program, one table of numbers.

- A lab program lives in `lab/<topic>/` with its own `CMakeLists.txt` and is built with
  `build.cmd <your build name> lab/<topic>`. It runs through `pwsh -File tools\gpu.ps1 <exe> [args]` and nothing else.
- It finishes in under a minute and prints `RESULT` lines in the format of `lab/common/lab.h` (`lab::report`).
- A test of reading speed uses far more data than the 24 MiB L2 cache (at least 512 MB, distinct for every
  repetition of the inner loop) and prints the raw read ceiling from the same run (`lab::raw_read`) next to it.
- A kernel that computes something is first proven correct against a plain CPU computation in the same program;
  the program exits 1 when the numbers differ. A fast wrong kernel is worth nothing.
- Each topic keeps a `README.md`: the question, the answer in one line, the table, and what was tried and rejected.
