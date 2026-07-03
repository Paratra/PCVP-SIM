"""Merge per-(Iph, contrast, seed-range) chunks into a single full_sweep.json.

The canonical input is ``runs/chunks/`` (final always-refine run with
``rho_refine_min=0.0`` and ``psr_refine_min=0.0``). Historical runs with the
older QC gates live in ``runs/_archive/`` and are used as fallbacks only when
their filenames are missing from the canonical directory.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_here, os.pardir))

# Highest priority (most recent) first.
CHUNK_DIRS = [
    os.path.join(_root, "runs", "chunks"),
    os.path.join(_root, "runs", "_archive", "chunks_v2"),
    os.path.join(_root, "runs", "_archive", "chunks_v1"),
]
OUT_PATH = os.path.join(_root, "runs", "full_sweep.json")


def main():
    seen = {}
    for d in CHUNK_DIRS:
        for f in sorted(glob.glob(os.path.join(d, "iph*_c*_s*.json"))):
            base = os.path.basename(f)
            if base not in seen:
                seen[base] = f
    files = sorted(seen.values())
    if not files:
        print("No chunks to merge.")
        sys.exit(1)

    records = []
    crb_tab = {}
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        records.extend(d.get("records", []))
        for k, v in (d.get("crb_table") or {}).items():
            crb_tab[k] = v

    err_store = defaultdict(list)
    for r in records:
        key = (r["method"], float(r["Iph"]), float(r["contrast"]))
        err_store[key].append(np.asarray(r["err_per_dir_pix"], dtype=np.float64))

    rmse_table = {}
    for (m, I, c), errs in err_store.items():
        arr = np.stack(errs, axis=0)
        rmse_per_dir = np.sqrt(np.nanmean(arr ** 2, axis=0))
        rmse_overall = float(np.sqrt(np.nanmean(arr ** 2)))
        mean_per_dir = np.nanmean(arr, axis=0)
        std_per_dir = np.nanstd(arr, axis=0)
        rmse_table[f"{m}|{I}|{c}"] = {
            "rmse_per_dir": rmse_per_dir.tolist(),
            "rmse_overall": rmse_overall,
            "mean_per_dir": mean_per_dir.tolist(),
            "std_per_dir": std_per_dir.tolist(),
            "n_seeds": int(arr.shape[0]),
        }

    out = {
        "records": records,
        "rmse_table": rmse_table,
        "crb_table": crb_tab,
        "meta": {
            "n_chunks_merged": len(files),
            "chunk_files": [os.path.basename(f) for f in files],
            "source_dirs": [os.path.basename(os.path.dirname(f)) for f in files],
        },
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f)
    print(f"Merged {len(files)} chunks, {len(records)} records -> {OUT_PATH}")

    import pprint
    summary = {}
    for k, v in rmse_table.items():
        summary[k] = f"rmse_overall={v['rmse_overall']:.4f} n={v['n_seeds']}"
    pprint.pprint(summary)


if __name__ == "__main__":
    main()
