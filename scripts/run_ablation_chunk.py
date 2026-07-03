"""Run ablation for one Iph level; seeds 0-3."""
from __future__ import annotations

import json
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_here, os.pardir))
if _root not in sys.path:
    sys.path.insert(0, _root)

from benchmarks.ablation import run_ablation, ABLATION_CONFIGS
from benchmarks.configs import SEEDS_ABLATION, microtubules_baseline


def main():
    Iph = float(sys.argv[1])
    out_path = sys.argv[2]
    base = microtubules_baseline(contrast=0.9)
    t0 = time.time()
    res = run_ablation(base, Iph_list=[Iph], seeds=SEEDS_ABLATION,
                       configs=ABLATION_CONFIGS, verbose=True)
    dt = time.time() - t0
    print(f"[abl Iph={Iph}] elapsed={dt:.1f}s")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"Iph": Iph, "results": res, "elapsed_sec": dt}, f)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
