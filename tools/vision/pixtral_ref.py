"""pixtral_ref.py - the reference for tests/vision/pixtral_check: mistral_common's image preprocessing and Mistral 5's
image encoder in PyTorch (float32, written after vLLM's pixtral.py: VisionTransformer, PatchMerger,
VisionLanguageAdapter), on the same picture; compares patches and rows with what pixtral_check wrote.

    python pixtral_ref.py <checkpoint dir> <picture> <out prefix of pixtral_check>

REF_SAVE=<file> keeps the reference rows (tests/vision/data/pixtral_shapes.ref.bf16 was made so, from the float32
encoder, for pixtral_check --compare).

Needs torch, safetensors, numpy, PIL and mistral_common (NVIDIA's vLLM container has them)."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

ckpt, picture, prefix = sys.argv[1:4]
params = json.load(open(f"{ckpt}/params.json"))
ve = params["vision_encoder"]
W, FF, L, H = ve["hidden_size"], ve["intermediate_size"], ve["num_hidden_layers"], ve["num_attention_heads"]
ps, theta, E = ve["patch_size"], ve["rope_theta"], params["dim"]
hd = W // H
meta = json.load(open(prefix + ".json"))

# ---- preprocessing: mistral_common's own
from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs
from mistral_common.protocol.instruct.chunk import ImageChunk

enc = ImageEncoder(ImageConfig(image_patch_size=ps, max_image_size=ve["max_image_size"],
                               spatial_merge_size=ve["spatial_merge_size"]),
                   SpecialImageIDs(img=ve["image_token_id"], img_break=ve["image_break_token_id"],
                                   img_end=ve["image_end_token_id"]))
img = Image.open(picture)
encoding = enc(ImageChunk(image=img))
pix = np.asarray(encoding.image, dtype=np.float32)      # [3][H][W]
tokens = list(encoding.tokens)
C, Hh, Ww = pix.shape
gy, gx = Hh // ps, Ww // ps
print(f"mistral_common: picture {img.size} -> {Ww} x {Hh}, grid {gy} x {gx}; ours {meta['width']} x {meta['height']}, "
      f"grid {meta['gy']} x {meta['gx']}")
assert (gy, gx) == (meta["gy"], meta["gx"]), "the grids differ"
# token layout: per merged row gw x [IMG] then [IMG_BREAK]; the last row ends with [IMG_END]
gh, gw = gy // 2, gx // 2
want = []
for r in range(gh):
    want += [ve["image_token_id"]] * gw + [ve["image_break_token_id"] if r + 1 < gh else ve["image_end_token_id"]]
print("token layout:", "same" if tokens == want else f"DIFFERS ({len(tokens)} tokens vs {len(want)})")

ref_patches = pix.reshape(C, gy, ps, gx, ps).transpose(1, 3, 0, 2, 4).reshape(gy * gx, C * ps * ps)
ours = np.fromfile(prefix + ".patches.f32", dtype=np.float32).reshape(gy * gx, C * ps * ps)
d = np.abs(ours - ref_patches)
print(f"patches: max |diff| {d.max():.3e}, mean {d.mean():.3e} (values span {ref_patches.min():.2f} .. {ref_patches.max():.2f})")

# ---- the encoder, float32
dev = "cuda" if torch.cuda.is_available() else "cpu"
idx = json.load(open(f"{ckpt}/consolidated.safetensors.index.json"))["weight_map"]
cache = {}


import os
DT = torch.bfloat16 if os.environ.get("REF_BF16") else torch.float32   # REF_BF16=1: as vLLM runs it


def t(name):
    f = idx[name]
    if f not in cache:
        cache[f] = safe_open(f"{ckpt}/{f}", framework="pt", device="cpu")
    return cache[f].get_tensor(name).to(dev, DT)


def rms(x, w, eps=1e-5):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


with torch.no_grad():
    # the patch convolution as a product (BF16 conv2d gives wrong values on GB10 in NVIDIA's 26.09 container)
    x = torch.from_numpy(ref_patches).to(dev, DT) @ t("vision_encoder.patch_conv.weight").reshape(W, -1).T   # [n][W]
    x = rms(x, t("vision_encoder.ln_pre.weight"))
    freqs = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    hh, ww = torch.meshgrid(torch.arange(gy), torch.arange(gx), indexing="ij")
    ang = torch.cat([torch.outer(hh.reshape(-1).float(), freqs[::2]), torch.outer(ww.reshape(-1).float(), freqs[1::2])], -1)
    cis = torch.polar(torch.ones_like(ang), ang).to(dev)                       # [n][hd/2]
    if DT != torch.float32:   # vLLM's rope: in float32, back to the model's type
        def rope(q):
            qc = torch.view_as_complex(q.float().reshape(n, H, hd // 2, 2))
            return torch.view_as_real(qc * cis[:, None, :]).reshape(n, H, hd).to(DT)
    n = gy * gx
    if DT == torch.float32:
        def rope(q):
            qc = torch.view_as_complex(q.reshape(n, H, hd // 2, 2))
            return torch.view_as_real(qc * cis[:, None, :]).reshape(n, H, hd)

    for l in range(L):
        p = f"vision_encoder.transformer.layers.{l}."
        h = rms(x, t(p + "attention_norm.weight"))
        q = rope(h @ t(p + "attention.wq.weight").T)
        k = rope(h @ t(p + "attention.wk.weight").T)
        v = (h @ t(p + "attention.wv.weight").T).reshape(n, H, hd)
        qh, kh, vh = q.transpose(0, 1).float(), k.transpose(0, 1).float(), v.transpose(0, 1).float()
        o = (torch.softmax(qh @ kh.transpose(1, 2) / hd ** 0.5, -1) @ vh).transpose(0, 1).to(DT)   # plain math
        x = x + o.reshape(n, W) @ t(p + "attention.wo.weight").T
        h = rms(x, t(p + "ffn_norm.weight"))
        x = x + (F.silu(h @ t(p + "feed_forward.w1.weight").T) * (h @ t(p + "feed_forward.w3.weight").T)) @ t(p + "feed_forward.w2.weight").T
    x = rms(x, t("pre_mm_projector_norm.weight"), params["norm_eps"])
    grid = x.view(gy, gx, W).permute(2, 0, 1)[None]
    x = F.unfold(grid, kernel_size=2, stride=2).view(W * 4, -1).t()            # [nm][4W]
    x = x @ t("patch_merger.merging_layer.weight").T
    x = F.gelu(x @ t("vision_language_adapter.w_in.weight").T, approximate="tanh")
    ref = (x @ t("vision_language_adapter.w_out.weight").T).float().cpu().numpy()
    if os.environ.get("REF_SAVE"):   # float32, or BF16 (rounded to nearest even) for a name ending in .bf16
        name = os.environ["REF_SAVE"]
        if name.endswith(".bf16"):
            u = np.ascontiguousarray(ref, dtype=np.float32).view(np.uint32)
            ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tofile(name)
        else:
            ref.tofile(name)
    if os.environ.get("REF_OTHER"):   # compare with another reference's rows (float32 file)
        o = np.fromfile(os.environ["REF_OTHER"], dtype=np.float32).reshape(ref.shape)
        c = (o * ref).sum(1) / (np.linalg.norm(o, axis=1) * np.linalg.norm(ref, axis=1))
        print(f"this reference vs {os.environ['REF_OTHER']}: cosine min {c.min():.6f} mean {c.mean():.6f}; "
              f"relative error {np.linalg.norm(o - ref) / np.linalg.norm(ref):.4e}")

raw = np.fromfile(prefix + ".rows.bf16", dtype=np.uint16).astype(np.uint32) << 16
got = raw.view(np.float32).reshape(ref.shape)
cos = (got * ref).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1))
rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
print(f"rows {ref.shape}: cosine min {cos.min():.6f} mean {cos.mean():.6f}; relative error {rel:.4e}; "
      f"max |diff| {np.abs(got - ref).max():.3e} (|ref| max {np.abs(ref).max():.2f})")
bad = np.argsort(cos)[:8]
print("worst rows (merged row, column, cosine, |ref|):",
      [(int(i) // (gx // 2), int(i) % (gx // 2), round(float(cos[i]), 4), round(float(np.linalg.norm(ref[i])), 2)) for i in bad])
print("rows with cosine < 0.99:", int((cos < 0.99).sum()), "of", len(cos))
print("encode ms:", meta["ms"], "load s:", meta["load_s"])
