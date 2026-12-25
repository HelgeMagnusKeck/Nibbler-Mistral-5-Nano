"""Golden dump of the hVQ release's PyTorch reference (tools/nemo_ref.py there) in nano_golden's format, with the experts
decoded from the hVQ parts: what the engine must give, sublayer by sublayer, up to the trunk's quantization. Runs in the
pytorch container on GB10. Works on a slice (slice.py): sublayers 0..L-1, then the head on what they give.

  python3 golden.py --ref <release>/tools --trunk DIR --vq DIR --ids FILE --out DIR [--layers 92] [--r13]"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
for a in ("--ref", "--trunk", "--vq", "--ids", "--out"):
    ap.add_argument(a, type=Path, required=True)
ap.add_argument("--layers", type=int, default=92)
ap.add_argument("--r13", action="store_true", help="without the residuals")
a = ap.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, str(a.ref))
import torch  # noqa: E402

import nemo_ref as R  # noqa: E402
import nemo_source as S  # noqa: E402
import nemo_vq_format as F  # noqa: E402
import nemo_vq_student as V  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
# the reference opens consolidated-*.safetensors
view = Path(tempfile.mkdtemp())
for p in a.trunk.iterdir():
    if p.suffix in (".safetensors", ".json"):
        os.symlink(p, view / p.name.replace("trunk-", "consolidated-"))


class Parts(V.PartsOverride):
    def experts(self, prefix, device):
        return V.LazyVqExperts(self.parts[prefix], device, residual=not a.r13)


ids = [int(x) for x in a.ids.read_text().replace(",", " ").split()]
T, D, dev = len(ids), R.DIM, "cuda:0"
src = S.Source(view)
parts = {f"layers.{i}.": a.vq / F.part_name(i) for i, _, moe in R.UNITS if moe and i < a.layers}
W = R.Weights(src, dev, [Parts(parts)])
streams = np.zeros((R.MTP_DEPTH and len(R.PATTERN), T, 3, D), np.float32)
outs = np.zeros((len(R.PATTERN), T, D), np.float32)
rexp, sub = [], [0]
write = R.write_


def record(st, update, *logits):
    r = write(st, update, *logits)
    outs[sub[0]] = update.float().cpu().numpy()
    streams[sub[0]] = st.float().cpu().numpy()
    sub[0] += 1
    return r


class Tap(R.NoTap):
    def route(self, prefix, rin, ids_, w):
        rexp.append(ids_.cpu().numpy().astype(np.int32))


R.write_ = record
t0 = time.time()
with torch.inference_mode():
    emb = R.embed_tokens(src, ids, dev)
    tr = R.Trunk(W, [T], dev, tap=Tap(), log=print)
    tr.embed([emb])
    tr.run(last=a.layers - 1)
    h = tr.final()[0]
    lg = R.logits(W, h)
top = lg.topk(20, dim=-1)
a.out.mkdir(parents=True, exist_ok=True)
n_moe = sum(moe for _, _, moe in R.UNITS)
rx = np.full((n_moe, T, R.TOPK), -1, np.int32)
rx[:len(rexp)] = np.stack(rexp) if rexp else rx[:0]
for name, x in (("embedding.f32", emb.float()), ("final_hidden.f32", h.float()), ("logits_last.f32", lg[-1]), ("logits_top20_vals.f32", top.values),
                ("logits_top20_ids.i32", top.indices.int())):
    x.cpu().numpy().tofile(a.out / name)
streams.tofile(a.out / "streams.f32"), outs.tofile(a.out / "sublayer_out.f32"), rx.tofile(a.out / "router_experts.i32")
lg.cpu().numpy().tofile(a.out / "logits_all.f32")
(a.out / "ids.json").write_text(json.dumps({"ids": ids}))
(a.out / "generated.json").write_text(json.dumps({"greedy_ids": []}))
(a.out / "manifest.json").write_text(json.dumps({"what": "nemo_ref.py with hVQ experts", "sublayers": sub[0], "r13": a.r13,
                                                 "options": {"bf16_act": True, "mx8": False, "fp8_kv": True}}))
print(f"{T} tokens, {sub[0]} sublayers, {time.time() - t0:.1f} s; top-1 of the last row {int(top.indices[-1, 0])}")
