"""Run the VP-SIM ablation study."""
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
from benchmarks.configs import (
    IPH_LIST_ABLATION,
    SEEDS_ABLATION,
    microtubules_baseline,
)


def main():
    base = microtubules_baseline(contrast=0.9)

    t0 = time.time()
    results = run_ablation(
        base_params=base,
        Iph_list=list(IPH_LIST_ABLATION),
        seeds=SEEDS_ABLATION,
        configs=ABLATION_CONFIGS,
        verbose=True,
    )
    dt = time.time() - t0
    out = {
        "configs": {k: v for k, v in ABLATION_CONFIGS.items()},
        "Iph_list": list(IPH_LIST_ABLATION),
        "seeds": list(SEEDS_ABLATION),
        "results": results,
        "elapsed_sec": dt,
    }
    out_path = os.path.join(_root, "runs", "ablation.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"[ablation] elapsed={dt:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
