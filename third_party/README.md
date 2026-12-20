# third_party - code by others in the server

Nibbler's own code is the rest of the repository. Code by others is used only where its license lets Nibbler stay
under the MIT License, and kept only where a measurement says it pays (AGENTS.md). Every library the server uses is
listed here. Each folder holds the files as downloaded, unchanged, and names where they came from.

| Folder | What | Version, source | License |
| --- | --- | --- | --- |
| `stb/stb_image.h` | image decoder (JPEG, PNG, BMP, GIF, ...) | v2.34, github.com/nothings/stb commit 1da9ade1e66195252114f5da497f244704a6c58d (2026-11-19), sha256 dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020 | MIT or public domain (end of the file) |
| `cutlass/` (`include/`, `tools/util/include/`, `LICENSE.txt`) | NVIDIA's CUDA templates for matrix products (block-scaled FP4/FP8 on Blackwell); header-only, compiled in. Kept only where a measurement says it pays (Nibbler's lab/cutlass: Nano's trunk prompt products 1.4-1.8x) | v4.9.0, github.com/NVIDIA/cutlass commit 0383f97e16189dd5872503395e2f9be7dcf26c3f (2026-12-02) | BSD-3-Clause (`cutlass/LICENSE.txt`) |

Not in this folder:
- FFmpeg (`ffmpeg.exe`, `ffprobe.exe`; on Linux `ffmpeg`, `ffprobe`) as an external program, when it is on PATH:
  never linked, never shipped.
- libcurl on Linux (`libcurl.so.4`, the system's; its headers from `libcurl4-openssl-dev` at build time): linked
  dynamically, never shipped. On Windows WinHTTP does this work.

No longer used: NVIDIA's cuBLASLt ran the vision tower's matrix products until 2026-12-11. Its DLL
(`cublasLt64_13.dll`, 344 MB, shippable under the CUDA Toolkit EULA's Attachment A) made the release zip 245 MB
instead of 8, so the tower now uses our own kernel (src/vision).
