"""Noiseless cross-validation audit.

Runs every registered method on a clean, noise-free SIM stack and reports:

  * ground-truth error ``||q_est - q_true||`` per direction, per method
  * pairwise disagreement across sub-pixel methods:
        max_{m1, m2}  max_dir  || q_est[m1] - q_est[m2] ||
  * explicit flagging of any method whose mean error exceeds a tolerance.

Rationale
---------
If every method is implemented correctly, at zero noise they should all
recover the ground-truth wave-vector to (sub-)pixel precision (integer-pixel
methods like POP/ACR/IRT have a hard floor at |q - round(q)| ~= 0.3 pix,
which is *correct* behavior for them).  Any sub-pixel method that lands far
from the others is a bug signal -- not a statistical fluctuation, because
the signal is identical.

Output
------
* ``runs/audit_noiseless.json`` -- machine-readable record per (seed, method).
* Stdout: formatted pass/fail table.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack, estimate_q_vp
from vpsim.recon import demodulate_3dirs_3phases
from vpsim.fft_utils import build_pupil, otf_from_pupil
from baselines import run_baseline


# Default list: registry-active methods.  PCVP replaces the legacy
# ``vp_ev_free`` key.  POP / ACR / IRT are included even though they are
# integer-pixel on q: the per-direction q error is expected to land on the
# ~0.71 px pixel-quantisation floor and is excluded from the sub-pixel
# cluster check via INTEGER_PIXEL_METHODS below; the audit still records
# their phase estimates for downstream phase-accuracy comparisons.
METHODS = [
    # Sub-pixel q estimators
    "pcvp",
    "pca", "cor", "fairsim", "flexsim",
    # Integer-pixel / phase estimators
    "pop", "acr", "irt",
    # ---- DISABLED in the registry (will raise unless re-enabled) ----
    # "vp", "vp_ev_free", "vp_ev",
    # "dcor",
]

# Integer-pixel methods have a systematic floor ~= average fractional part
# of the true q. They are NOT expected to match the sub-pixel cluster.
INTEGER_PIXEL_METHODS = {"pop", "acr", "irt"}

# Tolerance for "sub-pixel methods should agree" check.
SUBPIXEL_TOL_PIX = 0.05   # flag anything whose mean error exceeds this

SEEDS = [0, 1, 2]

BASE_PARAMS = dict(
    H=256, W=256, dx=135e-9,
    lambda_ex=525e-9, lambda_em=525e-9,
    NA_illum=0.8, NA_det=0.8,
    eta=0.85,
    n_angles=3, n_phases=3,
    Iph=5000.0, contrast=0.9,
    phantom="microtubules",
    add_poisson=False, background=0.0,       # no noise sources at all
)

PEAK_NORMALISATION = 255.0


def q_true_from_meta(meta):
    H = int(meta["H"]); W = int(meta["W"]); dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k * np.sin(th) * H * dx, k * np.cos(th) * W * dx], axis=-1)


def _run_vp_native(stack, meta):
    H = int(meta["H"]); W = int(meta["W"])
    P, *_ = build_pupil(H, W, float(meta["dx"]),
                         float(meta["NA_det"]), float(meta["lambda_em"]),
                         dict(meta.get("zernike_coeffs", {}) or {}))
    OTF, _ = otf_from_pupil(P)
    n_a = int(meta.get("n_angles", 3))
    n_p = int(meta.get("n_phases", 3))
    s3 = np.asarray(stack, dtype=np.float64).reshape(n_a, n_p, H, W)
    bands, _ = demodulate_3dirs_3phases(s3, assume_in_spatial=True)
    q, _ = estimate_q_vp(bands, OTF)
    return q


def run_one(name, stack, meta):
    if name == "vp":
        return _run_vp_native(stack, meta)
    return run_baseline(name, stack, meta)


def main():
    print("=" * 76)
    print("Noiseless cross-validation audit")
    print(f"  config: {BASE_PARAMS['H']}x{BASE_PARAMS['W']}, "
          f"NA={BASE_PARAMS['NA_det']}, lambda={BASE_PARAMS['lambda_em']*1e9:.0f} nm, "
          f"eta={BASE_PARAMS['eta']}, Iph={BASE_PARAMS['Iph']}, "
          f"contrast={BASE_PARAMS['contrast']}")
    print(f"  seeds={SEEDS}, methods={METHODS}")
    print("=" * 76)

    # Collect per-seed, per-method q_est and error
    per_method_errs: Dict[str, List[np.ndarray]] = defaultdict(list)
    per_method_qs: Dict[str, List[np.ndarray]] = defaultdict(list)
    q_trues: List[np.ndarray] = []
    per_method_times: Dict[str, List[float]] = defaultdict(list)

    for seed in SEEDS:
        p = SimParams(**{**BASE_PARAMS, "obj_seed": int(seed)})
        stack_clean, meta, *_ = simulate_stack(p)
        peak = float(np.max(np.abs(stack_clean)))
        stack_scaled = stack_clean * (PEAK_NORMALISATION / peak)   # match noise-sweep scaling
        # NO NOISE ADDED -- stack_scaled is the final input
        q_true = q_true_from_meta(meta)
        q_trues.append(q_true)

        print(f"\n[seed={seed}]  true q (dy, dx) per direction:")
        for i, row in enumerate(q_true):
            print(f"    dir {i}: ({row[0]:+.4f}, {row[1]:+.4f})   |q|={np.hypot(*row):.4f}")
        print()

        for m in METHODS:
            t0 = time.time()
            try:
                q_est = run_one(m, stack_scaled, meta)
                err = np.linalg.norm(q_est - q_true, axis=-1)
                ok = True
            except Exception as e:
                q_est = np.full((3, 2), np.nan)
                err = np.full(3, np.nan)
                ok = False
            dt = time.time() - t0
            per_method_errs[m].append(err)
            per_method_qs[m].append(q_est)
            per_method_times[m].append(dt)
            tag = "" if ok else " [ERROR]"
            print(f"    {m:12s} err_per_dir = [{err[0]:.5f}, {err[1]:.5f}, {err[2]:.5f}]"
                  f"  mean={np.mean(err):.5f}  t={dt:.2f}s{tag}")

    print()
    print("=" * 76)
    print("Summary table  (averaged across seeds)")
    print("=" * 76)
    print(f"{'method':12s}  {'mean err':>12s}  {'max err':>12s}  "
          f"{'mean time':>10s}  {'status':>18s}")
    print("-" * 76)

    report_rows = []
    for m in METHODS:
        errs_flat = np.concatenate(per_method_errs[m])  # (seeds * 3,)
        mean_err = float(np.nanmean(errs_flat))
        max_err = float(np.nanmax(errs_flat))
        mean_t = float(np.mean(per_method_times[m]))

        if m in INTEGER_PIXEL_METHODS:
            status = "INT-floor (expected)"
            flag = False
        elif not np.all(np.isfinite(errs_flat)):
            status = "ERRORED"
            flag = True
        elif mean_err > SUBPIXEL_TOL_PIX:
            status = f"SUSPECT (> {SUBPIXEL_TOL_PIX} pix)"
            flag = True
        else:
            status = "OK"
            flag = False
        report_rows.append(dict(method=m, mean_err=mean_err, max_err=max_err,
                                  mean_time=mean_t, status=status, flag=flag))
        marker = " !" if flag else "  "
        print(f"{m:12s}  {mean_err:>12.5f}  {max_err:>12.5f}  "
              f"{mean_t:>10.3f}  {status:>18s}{marker}")

    # Pairwise disagreement, sub-pixel methods only
    print()
    print("=" * 76)
    print("Pairwise disagreement between SUB-PIXEL methods")
    print("  (max over directions, averaged over seeds)")
    print("=" * 76)
    sub_pix_methods = [m for m in METHODS if m not in INTEGER_PIXEL_METHODS]
    mat = np.zeros((len(sub_pix_methods), len(sub_pix_methods)))
    for i, m1 in enumerate(sub_pix_methods):
        for j, m2 in enumerate(sub_pix_methods):
            if i == j:
                continue
            # average over seeds of (max over directions of ||q[m1]-q[m2]||)
            dmax_seeds = []
            for s in range(len(SEEDS)):
                q1 = per_method_qs[m1][s]
                q2 = per_method_qs[m2][s]
                d = np.linalg.norm(q1 - q2, axis=-1)
                dmax_seeds.append(float(np.nanmax(d)))
            mat[i, j] = float(np.nanmean(dmax_seeds))
    # Pretty-print
    hdr = " " * 14 + "".join(f"{m[:10]:>11s}" for m in sub_pix_methods)
    print(hdr)
    for i, m1 in enumerate(sub_pix_methods):
        vals = "".join(f"{mat[i, j]:>11.5f}" if i != j else f"{'-':>11s}"
                       for j in range(len(sub_pix_methods)))
        print(f"{m1:14s}" + vals)
    print()
    print(f"Max off-diagonal pairwise disagreement: {np.max(mat):.5f} pix")
    print(f"Tolerance (expected agreement for correct implementations): < {SUBPIXEL_TOL_PIX} pix")

    # Save machine-readable record
    out = {
        "config": {k: v for k, v in BASE_PARAMS.items()},
        "peak_normalisation": PEAK_NORMALISATION,
        "seeds": SEEDS,
        "methods": METHODS,
        "q_trues": [q.tolist() for q in q_trues],
        "per_method": {
            m: {
                "q_est_per_seed": [q.tolist() for q in per_method_qs[m]],
                "err_per_dir_per_seed": [e.tolist() for e in per_method_errs[m]],
                "mean_err": float(np.nanmean(np.concatenate(per_method_errs[m]))),
                "max_err": float(np.nanmax(np.concatenate(per_method_errs[m]))),
                "mean_time_s": float(np.mean(per_method_times[m])),
            } for m in METHODS
        },
        "pairwise_disagreement": {
            "subpixel_methods": sub_pix_methods,
            "matrix_pix": mat.tolist(),
            "max_pix": float(np.max(mat)),
        },
        "tolerance_subpixel_pix": SUBPIXEL_TOL_PIX,
        "integer_pixel_methods": sorted(INTEGER_PIXEL_METHODS),
        "report": report_rows,
    }
    out_path = os.path.join(_ROOT, "runs", "audit_noiseless.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")

    n_flagged = sum(1 for r in report_rows if r["flag"])
    if n_flagged:
        print(f"\n*** {n_flagged} method(s) flagged for further review. ***")
        sys.exit(1)
    else:
        print("\nAll sub-pixel methods agree within tolerance.  Audit step-2 PASS.")


if __name__ == "__main__":
    main()
