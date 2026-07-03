"""Benchmark VP-SIM Robust vs. VP-SIM baseline vs. FlexSIM faithful port
on the *real* 2D-SIM datasets shipped with FlexSIM (Soubies 2024).

On real data we don't have ground-truth wave vectors, so metrics are:

  * |q|       : magnitude per direction (pixels) -- sanity (should be < cutoff)
  * theta     : angle per direction (deg)
  * 120-residual : max residual after projecting the three estimates onto the
                  closed-form equal-|p|, 60-degree-apart (post sign-align)
                  triple.  A method that obeys the physical constraint has
                  residual near zero.
  * disagreement to baseline : |q_method - q_vp| per direction

Usage:
    python scripts/bench_flexsim_real.py                        # all direct-tif datasets
    python scripts/bench_flexsim_real.py --id 1_TIRF_Tubulin    # single dataset
    python scripts/bench_flexsim_real.py --methods vp vp_robust flexsim
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, os.pardir)))

from benchmarks.flexsim_examples import (
    discover_datasets, load_stack, FlexSIMDataset)
from baselines.api import run_baseline
from benchmarks.runner import _run_vp_sim


def _dispatch_method(key: str, stack: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Route a method name to the correct entry point with the shape it expects.

    - ``vp``             : VP-SIM plain, via benchmarks.runner._run_vp_sim, which
                            internally reshapes to (3, 3, H, W). Accepts (9,H,W)
                            or (3,3,H,W).
    - ``flexsim``: expects flat (nbOr*nbPh, H, W) = (9, H, W).
    - everything else    : delegate to baselines.api.run_baseline with the native
                            4-D (n_or, n_ph, H, W) layout from load_stack.
    """
    H, W = int(stack.shape[-2]), int(stack.shape[-1])
    flat = np.asarray(stack, dtype=np.float64).reshape(-1, H, W)  # (9, H, W)
    if key == "vp":
        return _run_vp_sim(flat, meta)
    # matlab_ports baselines (pca, cor, pop, irt, acr) and flexsim
    # expect a flat (N, H, W) stack. The native 4-D (n_or, n_ph, H, W) layout
    # from load_stack is for VP family and dcor/flexsim which accept either.
    if key in ("flexsim", "pca", "cor", "pop", "irt", "acr"):
        return run_baseline(key, flat, meta)
    return run_baseline(key, stack, meta)


# 120-degree-constrained fit residual -- closed-form over the three (qy, qx) pairs.
def _residual_120deg(q_yx: np.ndarray) -> float:
    """Given a (3, 2) array of (qy, qx), return the max residual (pixels) after
    projecting onto the equal-|p|, 3-direction SIM geometry.

    Note on geometry: 3-direction SIM has illumination directions spaced by
    60 deg in real space (since a sinusoid has 180 deg periodicity).  The
    corresponding q vectors in the FFT plane are spaced by 60 deg as well.
    Each q is only defined up to sign (q vs -q encodes the same modulation),
    so we first sign-align all three into the same half-plane, then fit
        q_i = r * (sin(theta_i + phi0), cos(theta_i + phi0))
    with theta = [0, pi/3, 2 pi/3] (60 deg apart) in order of ascending
    argument of the aligned q vectors.
    """
    if q_yx.shape[0] != 3:
        return float('nan')
    q = np.asarray(q_yx, dtype=np.float64)
    th = np.array([0.0, np.pi / 3.0, 2.0 * np.pi / 3.0])

    # Brute force over all 2^3 sign choices x 3! permutations (= 48 options).
    # This handles any sign-align or wrap-around failure robustly. Since each
    # (r, phi0) is closed form, the whole loop is ~microseconds.
    from itertools import permutations, product
    best = float('inf')
    for signs in product((1, -1), repeat=3):
        cand = np.array([s * q[i] for i, s in enumerate(signs)])
        for perm in permutations(range(3)):
            q_p = cand[list(perm)]
            A = (np.cos(th) * q_p[:, 0]).sum() - (np.sin(th) * q_p[:, 1]).sum()
            B = (np.sin(th) * q_p[:, 0]).sum() + (np.cos(th) * q_p[:, 1]).sum()
            r = np.hypot(A, B) / 3.0
            phi0 = np.arctan2(A, B)
            fit = np.stack([r * np.sin(th + phi0), r * np.cos(th + phi0)], axis=-1)
            res_max = float(np.linalg.norm(q_p - fit, axis=1).max())
            if res_max < best:
                best = res_max
    return best


def _run_on_dataset(ds: FlexSIMDataset, methods: List[str]) -> Dict[str, Any]:
    try:
        stack, meta = load_stack(ds)
    except Exception as e:
        return {"id": ds.id, "error": f"load_stack failed: {e}"}

    n_or = int(meta.get("n_angles") or stack.shape[0])
    H = int(meta["H"]); W = int(meta["W"])
    results: Dict[str, Any] = {
        "id": ds.id, "H": H, "W": W, "n_or": n_or,
        "n_ph": int(meta.get("n_phases") or stack.shape[1]),
        "NA": float(meta.get("NA_det", 0.0)),
        "lambda_em_um": float(meta.get("lambda_em", 0.0)) * 1e6,
        "dx_nm": float(meta.get("dx", 0.0)) * 1e9,
        "per_method": {},
    }

    # Reference for "disagreement": plain VP
    ref_q: Optional[np.ndarray] = None
    for m in methods:
        key = m.strip().lower()
        if n_or != 3 and key in ("vp", "vp_robust", "vp_multipeak", "vp_joint", "flexsim"):
            results["per_method"][key] = {
                "error": f"n_or={n_or}, method only supports n_or=3"}
            continue
        try:
            q_est = _dispatch_method(key, stack, meta)
            q_est = np.asarray(q_est, dtype=np.float64).reshape(-1, 2)
            entry = {
                "q_yx_pix":  q_est.tolist(),
                "mag_pix":   np.linalg.norm(q_est, axis=1).tolist(),
                "theta_deg": np.degrees(np.arctan2(q_est[:, 0], q_est[:, 1])).tolist(),
                "residual_120deg_pix": _residual_120deg(q_est),
            }
            if key == "vp":
                ref_q = q_est
            results["per_method"][key] = entry
        except Exception as e:
            results["per_method"][key] = {
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(limit=3),
            }

    # Compute disagreement to VP baseline for every method (if VP succeeded).
    if ref_q is not None:
        for key, entry in results["per_method"].items():
            if "error" in entry or key == "vp":
                continue
            q = np.asarray(entry["q_yx_pix"], dtype=np.float64)
            diff = np.linalg.norm(q - ref_q, axis=1)
            entry["disagree_vs_vp_pix"] = diff.tolist()
            entry["disagree_vs_vp_max_pix"] = float(diff.max())
    return results


def _print_summary(rows: List[Dict[str, Any]]):
    print()
    hdr = (f"{'dataset':<28s} {'method':<18s} {'|q| per dir (pix)':<30s} "
           f"{'120-res (pix)':>14s} {'dis|vs vp (pix)':>16s}")
    print(hdr); print("-" * len(hdr))
    for r in rows:
        if "error" in r:
            print(f"{r['id']:<28s} -- LOAD ERROR: {r['error']}")
            continue
        for m, entry in r["per_method"].items():
            if "error" in entry:
                print(f"{r['id']:<28s} {m:<18s} ERROR: {entry['error'][:50]}")
                continue
            mags = entry["mag_pix"]
            magstr = "[" + ", ".join(f"{x:.2f}" for x in mags) + "]"
            res120 = entry.get("residual_120deg_pix", float('nan'))
            dis = entry.get("disagree_vs_vp_max_pix", float('nan'))
            print(f"{r['id']:<28s} {m:<18s} {magstr:<30s} "
                  f"{res120:>14.3f} {dis:>16.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flexsim-root", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--id", action="append", default=None,
                    help="Restrict to these dataset ids (may be repeated)")
    ap.add_argument("--methods", nargs="+",
                    default=["vp", "vp_robust", "vp_multipeak", "vp_joint",
                             "flexsim", "fairsim",
                             "pca", "cor", "dcor", "pop", "irt", "acr"])
    ap.add_argument("--include-archives", action="store_true",
                    help="Also try datasets bundled as .rar/.7z (requires manual extraction)")
    ap.add_argument("--out", default=None,
                    help="Path to save a JSON of full per-direction results")
    args = ap.parse_args()

    dsets = discover_datasets(args.flexsim_root)
    if args.id:
        wanted = set(args.id); dsets = [d for d in dsets if d.id in wanted]
    if not args.include_archives:
        dsets = [d for d in dsets if d.is_directly_loadable()]
    print(f"Running on {len(dsets)} dataset(s)  methods={args.methods}")

    rows = []
    for ds in dsets:
        print(f"\n=== {ds.id} ===")
        r = _run_on_dataset(ds, args.methods)
        rows.append(r)
        if "error" not in r:
            for m, entry in r["per_method"].items():
                if "error" in entry:
                    print(f"  {m}: ERROR {entry['error'][:70]}")
                else:
                    mags = entry["mag_pix"]
                    print(f"  {m}: |q| = " + ", ".join(f"{x:.2f}" for x in mags)
                          + f"   120-res = {entry['residual_120deg_pix']:.3f} px")
        else:
            print(f"  LOAD FAIL: {r['error']}")

    _print_summary(rows)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"rows": rows, "methods": args.methods}, f, indent=2)
        print(f"\nJSON -> {args.out}")


if __name__ == "__main__":
    main()
