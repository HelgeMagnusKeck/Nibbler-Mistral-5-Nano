---
license: apache-2.0
base_model:
- nvidia/Qwen4-35B-A3B-NVFP4
base_model_relation: quantized
tags:
- nvfp4
- quantization
- nibbler
---

# Qwen4-35B-A3B dense layers in NVFP4, for Nibbler

This repository holds one weights file, `dense-nvfp4.safetensors`, and its manifests. It is **not a model you can load
on its own**. It is a side
file for [Nibbler](https://github.com/HelgeMagnusKeck/Nibbler), an inference server for Qwen4-35B-A3B on the NVIDIA N1X.

The checkpoint [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) stores the MoE
experts in 4 bits (NVFP4). Its other layers stay in 16 bits: attention, the linear-attention (GDN) projections and
the shared experts. This file holds those 16-bit layers quantized to 4 bits as well. With it, each generated token
reads fewer bytes, so Nibbler runs faster on a memory-bound laptop GPU.

## Use

You do not need to download it by hand. Nibbler's installer (the
[release zip](https://github.com/HelgeMagnusKeck/Nibbler/releases)) and the
[Nibbler App](https://github.com/HelgeMagnusKeck/Nibbler-App) download it from here into
`models\w4\dense-nvfp4.safetensors`, at a pinned commit, and check its SHA-256.

| | |
| --- | --- |
| File | `dense-nvfp4.safetensors`, 764,667,344 bytes |
| SHA-256 | `7c48f3905f74ca8b83eb083b028b1a5b640f305d33f3d1b35b853142af11ef3b` |
| Tensors | 780: weights in NVFP4 (E2M1 values, E4M3 scales per 16 values, one FP32 scale per matrix) |
| Used with | nvidia/Qwen4-35B-A3B-NVFP4 at commit `8e5a3e908c39c939720386f56dccabdcc4da79d1` |

Nibbler uses 4-bit weights only for the matrices where its quality gate allows them. It reads the others from the
checkpoint and runs them in 8 bits.

## How it was made

This is the third public version of the file (v3, 2026-12-20). Version 1 (SHA-256 `5c2bc46f...`, 2026-12-10) is
still at commit `c2eb9595a3252285d01b74163449905d0dbccfba` of this repository; older Nibbler releases download that one.

- **Source weights:** the checkpoint's 16-bit dense layers, byte for byte those of nvidia/Qwen4-35B-A3B-NVFP4 at
  the commit above (`dense-nvfp4.manifest.json` names the copy of the checkpoint they were read from).
- **Method:** the scales come from a Hessian-weighted search over the E4M3 scale codes. Then GPTQ runs with a static
  activation order over fixed natural 16-value blocks, damping 0.1. v3 solves the 80 matrices Nibbler loads in 4 bits
  by default (linear-attention input projections, attention q/k/v and output); the linear-attention output and the
  shared experts, which Nibbler keeps in 8 bits, are v1's bytes.
- **Hessians:** Nibbler's own forward pass (`tests/gate/w4_calib`) collects them on two halves of each part of the
  calibration corpus, with Qwen4's chat format applied and special tokens parsed, and sums them.
- **Calibration corpus:** only text that may be published, 2,815,530 tokens read. It has no private conversations,
  user documents or other people's private code. The manifests `dense-nvfp4.manifest.json`,
  `calib/corpus.manifest.json` and `calib/<part>/corpus.manifest.json` list every source file and the hashes of all
  halves.

  | Part | What | License | Tokens read |
  | --- | --- | --- | --- |
  | v1 | v1's corpus unchanged: Python standard library sources and pydoc topics, Nibbler code and docs, 772,483 tokens the model wrote itself | PSF-2.0, MIT, model output | 1,075,808 |
  | pub | 15 public repositories at a release tag: Newtonsoft.Json, Humanizer, Polly (C#), lodash, express, axios (JavaScript), zod, ky (TypeScript), fmt (C++), ripgrep (Rust), cobra (Go), gson (Java), the Rust book in English, German and Chinese | MIT, BSD-3-Clause, Apache-2.0 | 617,159 |
  | gen3 | 211 conversations run on Nibbler with these 4-bit layers off, 485,421 tokens written by the model: new code, multi-turn edits returning whole files, JSON answers, questions on long documents (4K-12K tokens, also German and Chinese), agent sessions of up to 14 requests on the sources above | model output on the sources above | 1,122,563 |

- **Tools:** `tools/w4cal/generate.py`, `tools/w4cal/generate3.py`, `tools/w4cal/corpus.py`, `tools/w4cal/w4cal.py`
  and `tests/gate/w4_calib` in the [Nibbler repository](https://github.com/HelgeMagnusKeck/Nibbler).

## Quality

Nibbler's gate compares output token probabilities against the checkpoint without this file. It does so on a
held-out set the corpus never saw, in two ways:
- forced: the reference text is fed in;
- free: the model writes its own text.

| | v3 (this file) | v1 |
| --- | --- | --- |
| forced output dNLL (limit +0.005) | +0.0035 | +0.0046 |
| forced mean KLD, first 2048 positions | 0.0302 | 0.0315 |
| free output dNLL (95 % bound) | -0.0013 (+0.0107) | -0.0032 (+0.0083) |
| free gate | PASS (0.83 % of safe steps lost) | PASS (0.83 %) |

Nibbler's author runs a second file, made from the same method on a corpus that is not published. On 27 new-code
prompts in C++, C# and JavaScript, the drafter keeps 2.2 % more tokens per round with v3 than with that file
(3.98 against 3.90; v1: 3.81), so v3 writes code at least as fast.

The server's identity tests also pass with this file. These check that its batched, cached and drafted paths give
the same tokens as one plain forward pass.

## Requirements

The file only runs in Nibbler. Nibbler runs on:
- Windows 11 on Arm with an NVIDIA N1X (compute capability 12.1), or Linux on the same chip (DGX Spark, GB10);
- 128 GB of RAM, with a GPU memory share of at least 32 GiB;
- NVIDIA driver 616.41 or later on Windows, 580 or later on Linux;
- about 50 GB of free disk space.

## License

Apache License 2.0, as is the checkpoint it is made from.

This file is a modified work: the original 16-bit dense weights of Qwen4-35B-A3B, quantized again to 4 bits as
described above. Copyright 2026 Alibaba Cloud for the original weights.
