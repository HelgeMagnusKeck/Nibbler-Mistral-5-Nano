"""Reads the safetensors headers of the checkpoint (no weights) and reports, per tensor group, its size and
how many of its bytes one decoded token has to read. Usage: python weights_budget.py <checkpoint dir>"""
import json, re, struct, sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
index = json.loads((root / 'model.safetensors.index.json').read_text())
shards = sorted(set(index['weight_map'].values()))
cfg = json.loads((root / 'config.json').read_text())['text_config']
n_exp, top_k = cfg['num_experts'], cfg['num_experts_per_tok']

SIZE = {'BF16': 2, 'F16': 2, 'F32': 4, 'F8_E4M3': 1, 'U8': 1, 'I8': 1, 'I32': 4, 'I64': 8, 'F8_E5M2': 1, 'BOOL': 1}
groups = defaultdict(lambda: [0, 0, set()])   # pattern -> [bytes, tensors, dtypes]
for s in shards:
    with open(root / s, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    for name, t in hdr.items():
        if name == '__metadata__':
            continue
        b = t['data_offsets'][1] - t['data_offsets'][0]
        pat = re.sub(r'\.\d+\.', '.N.', name)
        pat = re.sub(r'\.N\.(gate_up_proj|down_proj|gate_proj|up_proj)', r'.N.\1', pat)
        g = groups[pat]
        g[0] += b; g[1] += 1; g[2].add(t['dtype'])

def per_token(pat, b):
    """Bytes one decode step reads from this group."""
    if 'visual' in pat or 'vision' in pat or pat.startswith('mtp') or '.mtp.' in pat:
        return 0                                  # not on the text decode path
    if 'embed_tokens' in pat or 'ngram_embedding' in pat:
        return 0                                  # a few rows per token
    if '.mlp.experts.' in pat:
        return b * top_k / n_exp                  # 8 of 256 experts per layer
    return b

total = read = 0
rows = []
for pat, (b, cnt, dt) in groups.items():
    r = per_token(pat, b)
    total += b; read += r
    rows.append((r, b, pat, cnt, ','.join(sorted(dt))))
rows.sort(reverse=True)
print(f'{"per token MB":>13} {"total MB":>10}  tensors  dtype        name pattern')
for r, b, pat, cnt, dt in rows[:45]:
    print(f'{r / 2**20:13.1f} {b / 2**20:10.1f}  {cnt:7d}  {dt:<12} {pat}')
print(f'\nall tensors: {total / 2**30:.2f} GiB; one decoded token reads {read / 2**30:.2f} GiB of weights')

cats = defaultdict(float)
for r, b, pat, cnt, dt in rows:
    if r == 0: continue
    if '.mlp.experts.' in pat: c = 'routed experts (NVFP4)'
    elif 'lm_head' in pat: c = 'output head'
    elif 'shared_expert' in pat: c = 'shared expert'
    elif 'linear_attn' in pat: c = 'linear attention (30 layers)'
    elif 'self_attn' in pat: c = 'full attention (10 layers)'
    else: c = 'other (norms, router, hyper-connections, PLE, ...)'
    cats[c] += r
print()
for c, r in sorted(cats.items(), key=lambda x: -x[1]):
    print(f'{r / 2**30:7.3f} GiB  {100 * r / read:5.1f}%  {c}')
