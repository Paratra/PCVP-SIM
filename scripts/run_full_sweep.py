"""Full Monte-Carlo sweep: Iph x contrast x seeds x methods, with CRB reference.

Reproduces the headline comparison figure of the manuscript:
- Iph in {100, 300, 1000, 3000, 10000}
- contrast in {0.6, 0.9}
- seeds 0..7
- methods: vp, pca, cor, pop, acr, irt, dcor, flexsim
- CRB computed from the ground-truth object & meta

Output: runs/full_sweep.json (records + rmse_table + crb_table)
"""

from __future__ import annotations

import json
import os
import sys
import time

# Ensure project root is on path so `vpsim`, `baselines`, `theory` import when
# running as a standalone script (before `pip install -e .`).
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_here, os.pardir))
if _root not in sys.path:
    sys.path.insert(0, _root)

from benchmarks.configs import (
    BASELINE_METHODS,
    CONTRAST_LIST_FULL,
    IPH_LIST_FULL,
    SEEDS_FULL,
    microtubules_baseline,
)
from benchmarks.runner import run_sweep


def main():
    base = microtubules_baseline()

    t0 = time.time()
    out = run_sweep(
        methods=list(BASELINE_METHODS),
        base_params=base,
        Iph_list=list(IPH_LIST_FULL),
        contrast_list=list(CONTRAST_LIST_FULL),
        seeds=SEEDS_FULL,
        include_crb=True,
        verbose=True,
    )
    dt = time.time() - t0
    print(f"[full_sweep] elapsed={dt:.1f}s  #records={len(out['records'])}")

    out_path = os.path.join(_root, "runs", "full_sweep.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"[full_sweep] wrote {out_path}")


if __name__ == "__main__":
    main()
