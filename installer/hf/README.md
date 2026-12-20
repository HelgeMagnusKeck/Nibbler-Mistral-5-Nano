---
license: apache-2.0
base_model:
- RadixArk/Qwen4-35B-A3B-NVFP4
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

The checkpoint [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) stores the MoE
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
| SHA-256 | `5c2bc46f42e4836af9ee2988d58f532e0ede9373112c968990c3d8aa89870417` |
| Tensors | 780: weights in NVFP4 (E2M1 values, E4M3 scales per 16 values, one FP32 scale per matrix) |
| Used with | RadixArk/Qwen4-35B-A3B-NVFP4 at commit `7d83fac3c8f038eebf69d6373e332853fb5001a7`, or nvidia/Qwen4-35B-A3B-NVFP4 at commit `8e5a3e908c39c939720386f56dccabdcc4da79d1` (the same 16-bit layers, byte for byte) |

Nibbler uses 4-bit weights only for the matrices where its quality gate allows them. It reads the others from the
checkpoint and runs them in 8 bits.

## How it was made

- **Method:** the scales come from a Hessian-weighted search over the E4M3 scale codes. Then GPTQ runs with a static
  activation order over fixed natural 16-value blocks, damping 0.1, on all 150 dense matrices.
- **Hessians:** Nibbler's own forward pass (`tests/gate/w4_calib`) collects them on two halves of a calibration
  corpus. Each half is about 0.5 million tokens, and Qwen4's chat format is applied with special tokens parsed.
- **Calibration corpus:** only text that may be published, 1,075,808 tokens in 422 documents. It has no private
  conversations, user documents or other people's private code. The manifests `dense-nvfp4.manifest.json` and
  `calib/corpus.manifest.json` next to the file list every source file and the hashes of both halves.

  | Source | License | Tokens |
  | --- | --- | --- |
  | Python standard library sources | PSF-2.0 | 107,604 |
  | Python pydoc topics | PSF-2.0 | 39,769 |
  | Nibbler code | MIT | 91,988 |
  | Nibbler docs | MIT | 63,964 |
  | Text the model wrote itself (see below) | model output | 772,483 |

  The model-written part comes from about 300 prompts, run on Nibbler with these 4-bit layers off. There are agent
  tasks with tool calls (226,414 tokens), code in 10 languages (202,736), think-then-code (89,917), short snippets
  (70,213), prose (57,995), German (51,136) and Chinese (74,072).
- **Tools:** `tools/w4cal/generate.py`, `tools/w4cal/corpus.py`, `tools/w4cal/w4cal.py` and `tests/gate/w4_calib` in the [Nibbler repository](https://github.com/HelgeMagnusKeck/Nibbler).

## Quality

Nibbler's gate compares output token probabilities against the checkpoint without this file. It does so on a
held-out set the corpus never saw, in two ways:
- forced: the reference text is fed in;
- free: the model writes its own text.

| | Result |
| --- | --- |
| forced output dNLL [90 % interval] | +0.0046 [-0.0005, +0.0101] (limit +0.005) |
| free output dNLL (95 % bound) | -0.0032 (+0.0083) |
| free gate | PASS (0.83 % of safe steps lost) |

Nibbler's author runs a second file, made from the same method on a corpus that is not published. Against that file,
this one writes new C# and JavaScript code about 9-10 % slower, because the drafter's guesses are accepted less
often. C++ new code and rewrites run at the same speed.

The server's identity tests also pass with this file. These check that its batched, cached and drafted paths give
the same tokens as one plain forward pass.

## Requirements

The file only runs in Nibbler. Nibbler runs on:
- Windows 11 on Arm with an NVIDIA N1X (compute capability 12.1);
- 128 GB of RAM, with a GPU memory share of at least 32 GiB;
- NVIDIA driver 616.41 or later;
- about 50 GB of free disk space.

## License

Apache License 2.0, as is the checkpoint it is made from.

This file is a modified work: the original 16-bit dense weights of Qwen4-35B-A3B, quantized again to 4 bits as
described above. Copyright 2026 Alibaba Cloud for the original weights.
