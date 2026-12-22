"""NumPy reference for Mistral 5 Nano's Pixtral-style vision tower.

Generate a deterministic 256x256 blue-image golden file using the checkpoint's BF16 vision weights:
    python3 tools/vision/mistral_ref.py --model-dir DIR [--out FILE]
The output is consumed by tests/vision/mistral_tower_test.cpp. Products and tower boundaries are rounded to BF16,
matching the CUDA implementation; the NumPy matmuls use float32 accumulation.
"""
from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

HIDDEN, HEADS, HEAD_DIM, INTER, DEPTH = 2048, 16, 128, 6144, 30
PATCH, MERGE, OUTPUT = 14, 2, 3072
ROW_VALUES = 3 * PATCH * PATCH
EPS = np.float32(1e-5)
THETA = np.float32(10000.0)
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "tests" / "vision" / "data" / "mistral_blue.safetensors"


def bf16(x: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    bits = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return bits.view(np.float32)


class Checkpoint:
    def __init__(self, directory: Path):
        self.directory = directory
        index = json.loads((directory / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map = index["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}
        self.maps: dict[str, np.memmap] = {}

    def raw(self, name: str) -> np.ndarray:
        shard = self.weight_map.get(name)
        if shard is None:
            raise KeyError(f"checkpoint is missing {name}")
        if shard not in self.headers:
            path = self.directory / shard
            with path.open("rb") as stream:
                size = struct.unpack("<Q", stream.read(8))[0]
                header = json.loads(stream.read(size))
            self.headers[shard] = (8 + size, header)
        base, header = self.headers[shard]
        item = header[name]
        if item["dtype"] != "BF16":
            raise ValueError(f"{name} is {item['dtype']}, expected BF16")
        start, end = item["data_offsets"]
        if shard not in self.maps:
            self.maps[shard] = np.memmap(self.directory / shard, mode="r", dtype=np.uint8)
        return self.maps[shard][base + start : base + end].view(np.uint16).reshape(item["shape"])

    def weight(self, name: str) -> np.ndarray:
        return (self.raw(name).astype(np.uint32) << np.uint32(16)).view(np.float32)


def validate_config(directory: Path) -> None:
    params = json.loads((directory / "params.json").read_text(encoding="utf-8"))
    vision = params["vision_encoder"]
    expected = {
        "hidden_size": HIDDEN,
        "num_hidden_layers": DEPTH,
        "num_attention_heads": HEADS,
        "intermediate_size": INTER,
        "patch_size": PATCH,
        "spatial_merge_size": MERGE,
        "image_size": 1540,
        "num_channels": 3,
    }
    for key, value in expected.items():
        if vision.get(key) != value:
            raise ValueError(f"unsupported vision_encoder.{key}: {vision.get(key)!r}, expected {value}")
    if params.get("dim") != OUTPUT or abs(float(params.get("norm_eps", 0.0)) - 1e-5) > 1e-10:
        raise ValueError("unsupported Mistral text dimension or vision norm epsilon")
    if vision.get("mm_projector_id") != "patch_merge" or not vision.get("projector_gelu_tanh_approximate"):
        raise ValueError("unsupported Mistral vision projector")


def dense(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return bf16(x @ weight.T)


def rms_norm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    partial = np.zeros((x.shape[0], 256), dtype=np.float32)
    for offset in range(0, x.shape[1], 256):
        values = x[:, offset : offset + 256]
        partial += values * values
    step = 128
    while step:
        partial[:, :step] += partial[:, step : step * 2]
        step //= 2
    scale = np.float32(1.0) / np.sqrt(partial[:, :1] / np.float32(x.shape[1]) + EPS)
    return bf16((x * scale) * weight)


def make_patches() -> tuple[np.ndarray, tuple[int, int]]:
    # The C++ processor resizes this solid image from 256x256 to 280x280, producing a 20x20 patch grid.
    pixels = np.array([0, 0, 1], dtype=np.float32)
    normalized = (pixels - MEAN) / STD
    one = np.broadcast_to(normalized[:, None, None], (3, PATCH, PATCH)).reshape(1, ROW_VALUES)
    return np.repeat(one, 20 * 20, axis=0).copy(), (20, 20)


def rotary_tables(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    row = np.arange(height * width, dtype=np.int32) // width
    col = np.arange(height * width, dtype=np.int32) % width
    pair = np.arange(HEAD_DIM // 2, dtype=np.int32)
    frequency = np.where(pair < HEAD_DIM // 4, 2 * pair, 2 * (pair - HEAD_DIM // 4) + 1).astype(np.float32)
    exponent = frequency * np.float32(2.0 / HEAD_DIM)
    inverse = np.float32(1.0) / np.power(THETA, exponent)
    position = np.where(pair[None, :] < HEAD_DIM // 4, row[:, None], col[:, None]).astype(np.float32)
    angle = position * inverse[None, :]
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def rotate(qkv: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> None:
    for index in (0, 1):
        value = qkv[:, index]
        first, second = value[..., : HEAD_DIM // 2].copy(), value[..., HEAD_DIM // 2 :].copy()
        c, s = cos[:, None, :], sin[:, None, :]
        value[..., : HEAD_DIM // 2] = bf16(first * c - second * s)
        value[..., HEAD_DIM // 2 :] = bf16(first * s + second * c)


def attention(qkv: np.ndarray, scale: np.float32) -> np.ndarray:
    q = qkv[:, 0].transpose(1, 0, 2)
    k = qkv[:, 1].transpose(1, 0, 2)
    v = qkv[:, 2].transpose(1, 0, 2)
    scores = (q @ k.transpose(0, 2, 1)) * scale
    scores -= scores.max(axis=-1, keepdims=True)
    probabilities = np.exp(scores).astype(np.float32)
    probabilities /= probabilities.sum(axis=-1, keepdims=True, dtype=np.float32)
    result = bf16(probabilities) @ v
    return bf16(result.transpose(1, 0, 2).reshape(qkv.shape[0], HIDDEN))


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    inner = np.float32(0.7978845608028654) * (x + np.float32(0.044715) * (x * x * x))
    return x / (np.float32(1.0) + np.exp(-np.float32(2.0) * inner))


def run(ck: Checkpoint, patches: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    height, width = grid
    patch_weight = ck.weight("vision_encoder.patch_conv.weight").reshape(HIDDEN, ROW_VALUES)
    hidden = dense(bf16(patches), patch_weight)
    hidden = rms_norm(hidden, ck.weight("vision_encoder.ln_pre.weight"))
    cos, sin = rotary_tables(height, width)
    scale = np.float32(1.0 / np.sqrt(np.float32(HEAD_DIM)))

    for layer in range(DEPTH):
        prefix = f"vision_encoder.transformer.layers.{layer}."
        normalized = rms_norm(hidden, ck.weight(prefix + "attention_norm.weight"))
        qkv_weight = np.concatenate(
            [ck.weight(prefix + f"attention.w{name}.weight") for name in ("q", "k", "v")], axis=0
        )
        qkv = dense(normalized, qkv_weight).reshape(-1, 3, HEADS, HEAD_DIM)
        rotate(qkv, cos, sin)
        attended = attention(qkv, scale)
        projected = dense(attended, ck.weight(prefix + "attention.wo.weight"))
        hidden = bf16(hidden + projected)

        normalized = rms_norm(hidden, ck.weight(prefix + "ffn_norm.weight"))
        w13 = np.concatenate(
            [ck.weight(prefix + f"feed_forward.w{name}.weight") for name in ("1", "3")], axis=0
        )
        middle = dense(normalized, w13)
        gate, up = middle[:, :INTER], middle[:, INTER:]
        activated = bf16((gate / (np.float32(1.0) + np.exp(-gate))) * up)
        output = dense(activated, ck.weight(prefix + "feed_forward.w2.weight"))
        hidden = bf16(hidden + output)
        print(f"layer {layer + 1:02}/{DEPTH}", flush=True)

    normalized = rms_norm(hidden, ck.weight("pre_mm_projector_norm.weight"))
    image = normalized.reshape(height, width, HIDDEN)
    merged = np.stack(
        [image[0::2, 0::2], image[0::2, 1::2], image[1::2, 0::2], image[1::2, 1::2]], axis=-1
    ).reshape(-1, HIDDEN * 4)
    merged = dense(merged, ck.weight("patch_merger.merging_layer.weight"))
    projected = merged @ ck.weight("vision_language_adapter.w_in.weight").T
    projected = bf16(gelu_tanh(projected))
    return dense(projected, ck.weight("vision_language_adapter.w_out.weight"))


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    names = {np.dtype("float32"): "F32", np.dtype("int64"): "I64"}
    header: dict[str, dict] = {}
    payload, offset = [], 0
    for name, value in tensors.items():
        value = np.ascontiguousarray(value)
        header[name] = {
            "dtype": names[value.dtype],
            "shape": list(value.shape),
            "data_offsets": [offset, offset + value.nbytes],
        }
        payload.append(value.tobytes())
        offset += value.nbytes
    encoded = json.dumps({"__metadata__": {"reference": "Mistral 5 Nano BF16 NumPy tower"}, **header},
                         separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)))
        stream.write(encoded)
        for part in payload:
            stream.write(part)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    validate_config(args.model_dir)
    patches, grid = make_patches()
    started = time.time()
    output = run(Checkpoint(args.model_dir), patches, grid)
    write_safetensors(args.out, {
        "blue.grid": np.array(grid, dtype=np.int64),
        "blue.patches": patches,
        "blue.out": output,
    })
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB) in {time.time() - started:.1f} s")
    print(f"output shape {output.shape}, max abs {np.max(np.abs(output)):.6g}, rms {np.sqrt(np.mean(output**2)):.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
