"""Shared helpers of the kernel-family fixture generators: checkpoint tensors by name (docs/spec/tensors-main.tsv),
BF16 rounding, and the small named-array file the C++ tests read (tests/kern/fixture.h).

File format (little-endian): magic b"FP4FIX01", then records until the end:
  u32 name length, name bytes, u32 dtype (0 f32, 1 f64, 2 i32, 3 u8, 4 u16, 5 u64), u32 ndim, u64 dims[ndim], data.
"""
import struct
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CKPT = Path("<models>/RadixArk-Qwen4-35B-A3B-NVFP4")
_index = None


def tensor_index():
    global _index
    if _index is None:
        _index = {}
        with open(REPO / "docs" / "spec" / "tensors-main.tsv", encoding="utf-8") as f:
            next(f)
            for line in f:
                name, dtype, shape, nbytes, fname, off = line.rstrip("\n").split("\t")
                shp = () if shape == "scalar" else tuple(int(s) for s in shape.split("x"))
                _index[name] = (dtype, shp, int(nbytes), fname, int(off))
    return _index


_NP = {"BF16": np.uint16, "F32": np.float32, "I64": np.int64, "F8_E4M3": np.uint8}


def read_tensor(name):
    dtype, shape, nbytes, fname, off = tensor_index()[name]
    with open(CKPT / fname, "rb") as f:
        f.seek(off)
        raw = f.read(nbytes)
    return np.frombuffer(raw, dtype=_NP[dtype]).reshape(shape).copy()


def read_bytes(name, start, count):
    """`count` bytes of tensor `name` from byte `start` of its data."""
    dtype, shape, nbytes, fname, off = tensor_index()[name]
    assert start + count <= nbytes
    with open(CKPT / fname, "rb") as f:
        f.seek(off + start)
        return f.read(count)


def bf16_to_f64(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def bf16_round(x):
    """Round to the nearest BF16 (ties to even), through float32 first as the GPU does; returns float64."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32).astype(np.float64)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


_DT = {np.float32: 0, np.float64: 1, np.int32: 2, np.uint8: 3, np.uint16: 4, np.uint64: 5}


def write_fixture(path, arrays):
    with open(path, "wb") as f:
        f.write(b"FP4FIX01")
        for name, a in arrays.items():
            a = np.ascontiguousarray(a)
            code = _DT[a.dtype.type]
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)) + nb + struct.pack("<II", code, a.ndim))
            f.write(struct.pack(f"<{a.ndim}Q", *a.shape))
            f.write(a.tobytes())
    print(f"wrote {path} ({Path(path).stat().st_size} bytes, {len(arrays)} arrays)")
