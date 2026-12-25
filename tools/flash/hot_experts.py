"""Which experts get their residual: hot_experts.py <counts dir> <out file> <GiB>

counts dir: files NIBBLER_NANO_ROUTER wrote (u64 [36][512] counts, then f64 weights), one per kind of text; each kind
weighs the same. Only the release's 12 layers with residuals (format version 2) are candidates. Out: one byte per
[36 MoE layers + the MTP head's][512], for --vq-hot."""
import array, glob, os, sys

LAYERS, EXPERTS = 36, 512
WITH = [*range(12, 21), 22, 33, 35]            # MoE indices of checkpoint layers 33..51, 56, 81, 86
RES = (3708856320 - 2299273984) / 512          # bytes of one expert's residual (both matrices)
src, out, gib = sys.argv[1], sys.argv[2], float(sys.argv[3])
use = {}
for p in sorted(glob.glob(os.path.join(src, "*.bin"))):
    with open(p, "rb") as f:
        c = array.array("Q", f.read(LAYERS * EXPERTS * 8))
    use[os.path.basename(p)[:-4]] = [c[l * EXPERTS:(l + 1) * EXPERTS] for l in range(LAYERS)]
if not use:
    sys.exit(f"no counts in {src}")
share = {(l, e): sum(u[l][e] / max(1, sum(u[l])) for u in use.values()) / len(use) for l in WITH for e in range(EXPERTS)}
n = min(len(share), int(gib * 2**30 / RES))
hot = set(sorted(share, key=lambda k: -share[k])[:n])
marks = bytearray((LAYERS + 1) * EXPERTS)
for l, e in hot:
    marks[l * EXPERTS + e] = 1
with open(out, "wb") as f:
    f.write(marks)
print(f"{n} of {len(share)} experts, {n * RES / 2**30:.2f} GiB; per layer {[sum(marks[l * EXPERTS:(l + 1) * EXPERTS]) for l in WITH]}")
for k, u in use.items():
    print(f"  {k}: {sum(u[l][e] for l, e in hot) / sum(sum(u[l]) for l in WITH):.2f} of these layers' choices have a residual")
