#!/usr/bin/env python3
"""The basis file of the reduced head screen (src/nano/head_screen.h "Reduced"; option --head-basis).

usage: head_basis.py --head output.weight.bf16 --out basis.bin [--dims 2048] [--ridge 0.01] h.bin[:first:last:step] ...

--head: output.weight's BF16 bytes [262144][5632] as stored. h.bin: hidden rows of the model (nano_run --dump-h, bf16
[n][5632]). Needs a GPU with about 6 GB.

W_c: the head less its mean row w0. C: the hidden rows' second moment plus ridge x its mean eigenvalue. The best rank-d
form of W_c for rows of moment C comes from the d leading eigenvectors Q of C^1/2 W_c^T W_c C^1/2:
Bw = (C^1/2 Q)^T, Bx = (C^-1/2 Q)^T, and (Bw w)(Bx x) is close to w x. Quality is not in the file: measure it on rows the
file has not seen (nano_head_reduced).
"""
import argparse

import numpy as np
import torch

K, V = 5632, 262144


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--head", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dims", type=int, default=2048)
    p.add_argument("--ridge", type=float, default=0.01)
    p.add_argument("rows", nargs="+")
    a = p.parse_args()
    if a.dims < 256 or a.dims % 256 or a.dims > K // 2:
        p.error("--dims: a multiple of 256 up to 2,816")
    torch.set_grad_enabled(False)
    dev = "cuda"
    f32 = lambda u16: torch.from_numpy(u16.astype(np.int32) << 16).view(torch.float32)

    moment, n = torch.zeros(K, K, device=dev), 0
    for spec in a.rows:
        # the path may hold a drive letter: the slice is the last three fields
        part = spec.rsplit(":", 3)
        path, cut = (part[0], slice(*(int(x) if x else None for x in part[1:]))) if len(part) == 4 else (spec, slice(None))
        h = f32(np.fromfile(path, dtype=np.uint16).reshape(-1, K)[cut]).to(dev)
        moment += h.T @ h
        n += len(h)
    head = np.memmap(a.head, dtype=np.uint16, mode="r", shape=(V, K))
    step = 16384
    mean = sum(f32(head[i:i + step]).to(dev).double().sum(0) for i in range(0, V, step)).div(V).float()
    gram = torch.zeros(K, K, device=dev)
    for i in range(0, V, step):
        w = f32(head[i:i + step]).to(dev) - mean
        gram += w.T @ w

    e, u = torch.linalg.eigh((moment / n).double().cpu())
    lam = e.clamp(min=0) + a.ridge * e.mean()
    root, inv = (u * lam.sqrt()) @ u.T, (u * lam.rsqrt()) @ u.T
    _, q = torch.linalg.eigh(root @ gram.double().cpu() @ root)
    q = q.flip(1)[:, :a.dims]
    b16 = lambda t: t.T.contiguous().to(torch.bfloat16).view(torch.int16).numpy().tobytes()
    with open(a.out, "wb") as f:
        f.write(b"HBS1" + np.array([K, a.dims, 0], dtype=np.int32).tobytes() + mean.cpu().numpy().tobytes())
        f.write(b16((root @ q).float()) + b16((inv @ q).float()))
    print(f"{a.out}: {a.dims} dimensions from {n} hidden rows")


if __name__ == "__main__":
    main()
