"""Merge ablation chunks and save runs/ablation.json."""
from __future__ import annotations

import glob
import json
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_here, os.pardir))
if _root not in sys.path:
    sys.path.insert(0, _root)

CHUNK_DIR = os.path.join(_root, "runs", "ablation_chunks")
OUT = os.path.join(_root, "runs", "ablation.json")


def main():
    files = sorted(glob.glob(os.path.join(CHUNK_DIR, "iph*.json")))
    if not files:
        print("No ablation chunks.")
        sys.exit(1)

    all_configs = None
    iph_list = []
    results = {}
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        Iph = float(d["Iph"])
        iph_list.append(Iph)
        res_for_iph = d["results"]  # dict cfg -> {Iph -> stats}
        if all_configs is None:
            all_configs = list(res_for_iph.keys())
        for cfg in all_configs:
            results.setdefault(cfg, {})
            for ik, stats in res_for_iph[cfg].items():
                results[cfg][float(ik)] = stats

    from benchmarks.ablation import ABLATION_CONFIGS
    out = {
        "configs": ABLATION_CONFIGS,
        "Iph_list": sorted(iph_list),
        "results": results,
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh)
    print(f"Merged {len(files)} ablation chunks -> {OUT}")

    for cfg in all_configs:
        line = f"  {cfg:20s}"
        for I in sorted(iph_list):
            s = results[cfg].get(float(I))
            if s is None:
                line += "  (missing)"
            else:
                line += f"  Iph={I:>7g}: RMSE={s['rmse_overall']:.4f}"
        print(line)


if __name__ == "__main__":
    main()
