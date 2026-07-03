"""Run a single (Iph, contrast) chunk of the full sweep, save to JSON.

Usage: python run_sweep_chunk.py <Iph> <contrast> <seed_start> <seed_stop> <out.json>
"""
from __future__ import annotations

import json
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_here, os.pardir))
if _root not in sys.path:
    sys.path.insert(0, _root)

from benchmarks.configs import BASELINE_METHODS, microtubules_baseline
from benchmarks.runner import run_sweep


def main():
    Iph = float(sys.argv[1])
    c = float(sys.argv[2])
    seed_start = int(sys.argv[3])
    seed_stop = int(sys.argv[4])
    out_path = sys.argv[5]

    base = microtubules_baseline()

    t0 = time.time()
    out = run_sweep(
        methods=list(BASELINE_METHODS), base_params=base,
        Iph_list=[Iph], contrast_list=[c],
        seeds=tuple(range(seed_start, seed_stop)),
        include_crb=True, verbose=True,
    )
    dt = time.time() - t0
    print(f"[chunk Iph={Iph} c={c}] elapsed={dt:.1f}s n_records={len(out['records'])}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
