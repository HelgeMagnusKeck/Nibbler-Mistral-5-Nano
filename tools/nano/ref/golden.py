"""Golden dumps of the CPU reference (model.py) for the GPU engine's tests: one short chat prompt, every
per-position tensor a C++ test needs (embedding, the 3 streams after each of the 72 sublayers, sublayer outputs, final
hidden, logits, router choices), then a greedy continuation. Written outside the repo, described by manifest.json.

Usage (always with -I):
  python -I golden.py [--name capital-fr] [--user "What is the capital of France?"] [--effort low] [--gen 40]
                      [--out <ref>\\nano-golden] [--mx8] [--fp8-kv] [--f32-act] [--threads 8]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M  # noqa: E402  (sets the OpenBLAS thread count before numpy loads)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

DEFAULT_OUT = r"<ref>\nano-golden"
TOPN = 20


def save(folder, name, arr, dtype, files, desc, layout):
    a = np.ascontiguousarray(arr, dtype=dtype)
    a.tofile(folder / name)
    files[name] = {"dtype": {np.float32: "f32", np.int32: "i32"}[dtype], "shape": list(a.shape),
                   "layout": layout, "bytes": int(a.nbytes), "what": desc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=M.DEFAULT_CKPT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--name", default="capital-fr")
    ap.add_argument("--user", default="What is the capital of France?")
    ap.add_argument("--system", default=None)
    ap.add_argument("--effort", default="low", choices=["low", "high", "max"])
    ap.add_argument("--ids", help="raw comma-separated ids instead of a chat prompt")
    ap.add_argument("--gen", type=int, default=40, help="greedy tokens (stops early at </s>)")
    ap.add_argument("--mx8", action="store_true")
    ap.add_argument("--fp8-kv", action="store_true")
    ap.add_argument("--f32-act", action="store_true")
    ap.add_argument("--threads", default="8")
    a = ap.parse_args()

    T, tk = M.tekken()
    if a.ids:
        ids = [int(x) for x in a.ids.split(",") if x.strip()]
        messages = None
    else:
        ids = M.chat_ids(T, tk, a.user, a.effort, a.system)
        messages = ([{"role": "system", "content": a.system}] if a.system else []) + \
                   [{"role": "user", "content": a.user}]
    prompt_text = T.decode(tk, ids, keep_special=True)
    print(f"{len(ids)} ids: {ids}\nprompt: {prompt_text}")

    folder = Path(a.out) / a.name
    folder.mkdir(parents=True, exist_ok=True)
    model = M.NanoRef(M.Checkpoint(a.ckpt), bf16_act=not a.f32_act, mx8=a.mx8, fp8_kv=a.fp8_kv)

    dump = {}
    t0 = time.perf_counter()
    logits = model.forward(ids, dump=dump, log=print)
    t_prompt = time.perf_counter() - t0
    print(f"prompt pass: {t_prompt:.1f} s for {len(ids)} tokens ({t_prompt / len(ids):.2f} s per token)")

    n = len(ids)
    top_ids = np.argsort(-logits, axis=1, kind="stable")[:, :TOPN].astype(np.int32)
    top_vals = np.take_along_axis(logits, top_ids, axis=1).astype(np.float32)
    for p in range(n):
        print(f"  pos {p:2d} {T.decode(tk, [ids[p]], keep_special=True)!r:>16} -> "
              + ", ".join(f"{T.decode(tk, [int(t)], keep_special=True)!r} {v:.2f}"
                          for t, v in zip(top_ids[p, :5], top_vals[p, :5])))

    t1 = time.perf_counter()
    gen, steps = M.greedy(model, logits[-1], a.gen, log=print)
    t_gen = time.perf_counter() - t1
    text = T.decode(tk, gen, keep_special=True)
    print(f"generated ids: {gen}\ngenerated text: {text!r}")
    per_tok = (sum(s["seconds"] for s in steps) / len(steps)) if steps else None

    files = {}
    H, V = model.H, logits.shape[1]
    save(folder, "embedding.f32", dump["embedding"], np.float32, files,
         "tok_embeddings row of each prompt token (BF16 values widened)", "[pos][dim]")
    save(folder, "streams.f32", dump["streams"], np.float32, files,
         "the 3 residual streams after sublayer n's write, n = pattern index 0..71 (mixer or FFN); BF16 values "
         "unless f32_act", "[sublayer][pos][stream][dim]")
    save(folder, "sublayer_out.f32", dump["sublayer_out"], np.float32, files,
         "what sublayer n wrote: mixer output y (GDP/DSA after wo) or FFN output u (dense w2 output; MoE "
         "routed + shared summed in f32, not rounded)", "[sublayer][pos][dim]")
    save(folder, "final_hidden.f32", dump["final_hidden"], np.float32, files,
         "final read: wide_residual_readout + norm.weight, the head's input", "[pos][dim]")
    save(folder, "logits_top20_ids.i32", top_ids, np.int32, files,
         "ids of the 20 largest logits per position, descending (ties: lower id first)", "[pos][rank]")
    save(folder, "logits_top20_vals.f32", top_vals, np.float32, files,
         "the matching f32 logits", "[pos][rank]")
    save(folder, "logits_last.f32", logits[-1], np.float32, files,
         "all logits of the last prompt position (f32 head)", "[vocab]")
    save(folder, "router_experts.i32", dump["router_experts"], np.int32, files,
         "the 10 experts chosen per MoE layer and position, in selection order (largest sigmoid+bias key first; "
         "ties: lower expert index)", "[moe_layer][pos][k]")
    save(folder, "router_weights.f32", dump["router_weights"], np.float32, files,
         "their weights: unbiased sigmoid scores renormalised to sum 1, times routed_scale 3.16",
         "[moe_layer][pos][k]")

    with open(folder / "ids.json", "w", encoding="utf-8") as f:
        json.dump({"ids": ids, "prompt_text": prompt_text, "messages": messages,
                   "reasoning_effort": None if a.ids else a.effort}, f, ensure_ascii=False, indent=1)
    with open(folder / "generated.json", "w", encoding="utf-8") as f:
        json.dump({"greedy_ids": gen, "text": text,
                   "text_no_special": T.decode(tk, gen, keep_special=False),
                   "steps": steps}, f, ensure_ascii=False, indent=1)

    manifest = {
        "what": "Mistral 5 Nano CPU reference (tools/nano/ref/model.py), golden dump of one prompt",
        "checkpoint": str(a.ckpt),
        "byte_order": "little-endian, C order (last index fastest), no header",
        "n_pos": n, "dim": H, "vocab": V, "n_streams": model.NS,
        "pattern": model.pattern,
        "blocks": [{"mixer": b["mixer"], "kind": b["kind"], "ffn": b["ffn"], "ffn_kind": b["ffn_kind"]}
                   for b in model.blocks],
        "moe_layers": model.moe_layers,
        "moe_layers_note": "moe_layer index i of the router files = the i-th MoE block; its tensors are stored "
                           "under layers.<moe_layers[i]> (the mixer index), its FFN is sublayer moe_layers[i] + 1",
        "options": {"bf16_act": not a.f32_act, "mx8": a.mx8, "fp8_kv": a.fp8_kv,
                    "kv_cache": "fp8 (pow2 per 128)" if a.fp8_kv else "bf16",
                    "expert_activation": "relu(16 tanh(h/16))^2 in f32, one BF16 rounding (04 9.1 choice)"},
        "dsa_selection": dump["dsa_stats"],
        "files": files,
        "ids_file": "ids.json", "generated_file": "generated.json",
        "timing": {"prompt_seconds": round(t_prompt, 1), "prompt_seconds_per_token": round(t_prompt / n, 2),
                   "decode_seconds_per_token": None if per_tok is None else round(per_tok, 1),
                   "generate_seconds": round(t_gen, 1),
                   "threads": a.threads},
    }
    with open(folder / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"wrote {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
