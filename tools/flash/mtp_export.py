"""Draft head weights for NIBBLER_NANO_MTP_WEIGHTS (src/nano/weights.cpp).
mtp_export.py TRAINED.pt OUT              trained tensors (name -> tensor), rounded to BF16
mtp_export.py --release FOLDER LIKE.pt OUT   the release's own values of the same tensors: the way back for held weights"""
import json, os, struct, sys
import torch

def write(out, w):
    with open(out + '.tmp', 'wb') as f:
        f.write(b'NMTP1\0\0\0' + struct.pack('<I', len(w)))
        for n, t in w.items():
            t = t.to(torch.bfloat16).contiguous(); r, c = (1, t.numel()) if t.dim() == 1 else t.shape
            assert torch.isfinite(t.float()).all() and t.dim() < 3, n
            f.write(struct.pack('<I', len(n)) + n.encode() + struct.pack('<II', r, c)); t.reshape(-1).view(torch.uint16).numpy().tofile(f)
    os.replace(out + '.tmp', out); print(out, len(w), 'tensors', os.path.getsize(out), 'bytes')

if sys.argv[1] == '--release':
    from safetensors import safe_open
    d, like, out = sys.argv[2:5]; names = list(torch.load(like, map_location='cpu')); m = json.load(open(d + '/model.safetensors.index.json'))['weight_map']; have = os.listdir(d); w = {}
    for n in names:   # a view of the trunk may name its shards differently: by the shard's number
        g = m[n] if m[n] in have else [x for x in have if x.endswith('.safetensors') and x.split('-')[1:2] == m[n].split('-')[1:2]][0]
        with safe_open(d + '/' + g, 'pt') as z: w[n] = z.get_tensor(n)
    write(out, w)
else:
    write(sys.argv[2], torch.load(sys.argv[1], map_location='cpu'))
