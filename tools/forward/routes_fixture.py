"""Routing of EVERY position of the two ref_match prompts (tests/forward/fixtures/*_routes.safetensors).

tests/forward ref_match runs the engine with its expert choices forced to the reference's (design M1 decision by the
orchestrator: the engine's A1 rounding may flip a near-tied router choice, after which streams diverge legitimately).
The fixtures of tools/ref/forward_ref.py keep the routing of the 8 dumped positions only; forcing needs it for every
prompt position. This runs the same reference forward (imported, unchanged) over the same two prompts and writes
experts [T][40][8] (rank order) and expert_weights [T][40][8] for all T positions, plus the prompt for a check.

    python -I tools/forward/routes_fixture.py          (~30 s, reads the checkpoint through memory maps)
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REF = HERE.parents[1] / "ref" / "forward_ref.py"


def load_ref():
    spec = importlib.util.spec_from_file_location("forward_ref", REF)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["forward_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    fr = load_ref()
    m = fr.Model()
    cases = fr.fixture_cases(None)
    seqs = [c["ids"] for c in cases]
    res = m.forward(seqs, dump=[list(range(len(s))) for s in seqs])
    k = 0
    for c in cases:
        T = len(c["ids"])
        sl = slice(k, k + T)
        k += T
        # the dumped positions of the main fixture must agree with these rows (same reference, same arithmetic)
        main, _ = fr.read_safetensors(fr.FIXTURES / f"{c['name']}.safetensors")
        pos = main["positions"]
        same = np.array_equal(main["experts"], res["experts"][sl][pos])
        meta = {"what": "forward_ref.py routing of every position (for forced-routing ref_match)",
                "experts": "[T][40][8] routed experts in rank order; expert_weights the renormalised weights",
                "prompt": c["text"], "created": time.strftime("%Y-%m-%d"),
                "matches_main_fixture": str(bool(same))}
        path = fr.FIXTURES / f"{c['name']}_routes.safetensors"
        fr.write_safetensors(path, {"token_ids": np.asarray(c["ids"], np.int32),
                                    "experts": res["experts"][sl], "expert_weights": res["expert_weights"][sl]}, meta)
        print(f"{path.name}: {T} positions, dumped positions agree with {c['name']}.safetensors: {same}")
        if not same:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
