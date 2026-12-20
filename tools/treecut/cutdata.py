# cutdata.py - reads `batch_probe cutdata` files (the tree-cut predictor's data) into numpy arrays and labels every
# tree node against the greedy reply: label = the node's whole path equals the reply's next tokens.
import numpy as np

MAGIC = 0x43555435


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def load(path):
    """Returns (reply tokens, list of trees). A tree: dict pos, depth, cand, parent, token, p (per node, numpy), rows
    [1 + nodes, 2048] f32 (anchor first), label (per node: path accepted), plabel (parent accepted or root)."""
    raw = open(path, "rb").read()
    head = np.frombuffer(raw, np.int32, 2)
    assert head[0] == MAGIC, path
    off, trees = 8, []
    for _ in range(int(head[1])):
        pos, nn = np.frombuffer(raw, np.int32, 2, off)
        off += 8
        nodes = np.frombuffer(raw, np.int32, nn * 5, off).reshape(nn, 5)
        off += nn * 20
        rows = np.frombuffer(raw, np.uint16, (1 + nn) * 2048, off).reshape(1 + nn, 2048)
        off += (1 + nn) * 2048 * 2
        trees.append(dict(pos=int(pos), depth=nodes[:, 0].copy(), cand=nodes[:, 1].copy(), parent=nodes[:, 2].copy(),
                          token=nodes[:, 3].copy(), p=nodes[:, 4].copy().view(np.float32), rows=bf16_to_f32(rows)))
    n = int(np.frombuffer(raw, np.int32, 1, off)[0])
    reply = np.frombuffer(raw, np.int32, n, off + 4).copy()
    for t in trees:
        i, nn = t["pos"], len(t["depth"])
        lab = np.zeros(nn, bool)
        for v in range(nn):   # parents come before children (best-first order)
            e, par = t["depth"][v], t["parent"][v]
            ok_par = par < 0 or lab[par]
            lab[v] = ok_par and i + 1 + e < n and t["token"][v] == reply[i + 1 + e]
        t["label"] = lab
        t["plabel"] = np.array([par < 0 or lab[par] for par in t["parent"]], bool)
        t["known"] = np.array([i + 1 + e < n for e in t["depth"]], bool)
    return reply, trees
