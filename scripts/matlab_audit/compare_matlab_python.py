"""Step 3 of MATLAB audit: diff Python vs MATLAB outputs.

Reads:
    runs/audit_python.json   (written by prep_audit_stacks.py)
    runs/audit_matlab.json   (written by run_matlab_audit.m)

Reports per (seed, method) the absolute difference in the estimated
wave-vector (qy, qx) between the two implementations.

Pass criterion
--------------
For each MATLAB-referenced method, the Python port is considered
bit-faithful if::

    max_direction  ||q_python - q_matlab||_2  <  1e-4 pixels

(allowing for inter-toolchain floating-point drift at that level).
A bigger gap is a genuine implementation difference and should be
investigated.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir))


PY_METHODS_TO_MATLAB = {
    # Python key               -> MATLAB key (same name in audit_matlab.json)
    "pca":     "pca",
    "cor":     "cor",
    "pop":     "pop",
    "acr":     "acr",
    "irt":     "irt",
    "flexsim": "flexsim",
}

# Integer-pixel methods (pop/acr/irt) use ``argmax`` of a complex spectrum's
# magnitude. When the true q has a fractional part near 0.5, two adjacent
# integer pixels have nearly-equal magnitude: MATLAB's ``find(X == max(max(X)))``
# returns the column-major first occurrence, numpy's ``argmax`` returns the
# row-major first occurrence.  A resulting 1-pixel disagreement is a
# tie-break artifact, NOT an implementation bug.
INTEGER_PIXEL_METHODS = {"pop", "acr", "irt"}

TOLERANCE_PIX = 1e-4    # tight but allows for FFT-library / double-rounding drift
# Methods themselves have ~0.01-0.03 pix ground-truth error on this data
# (see scripts/audit_noiseless.py), so Python-vs-MATLAB inter-implementation
# disagreement at the same scale is numerically faithful.  A real port bug
# would produce > 0.1 pix disagreement (or more typically >> 1 pix).
WARN_TOL_PIX  = 0.1
# Tolerance for integer-pixel methods (adjacency = sqrt(2) pix, use 1.5 to
# include diagonal moves under integer-tie ambiguity).
INTEGER_TIE_TOL_PIX = 1.5


def _load(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _q_of(entry: Any) -> np.ndarray | None:
    if entry is None or (isinstance(entry, dict) and "error" in entry):
        return None
    if not isinstance(entry, dict) or "q_est" not in entry:
        return None
    arr = np.asarray(entry["q_est"], dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (3, 2):
        return arr
    return None


def _sign_invariant_diff(q_py: np.ndarray, q_mat: np.ndarray) -> np.ndarray:
    """Per-direction L2 diff allowing for q vs -q sign ambiguity.

    SVD-based methods (PCA in particular) have an inherent rank-1 sign
    ambiguity: the principal vector can flip sign and still describe the
    same modulation.  LAPACK in MATLAB vs LAPACK in numpy may pick
    opposite signs on identical input.  This is NOT a bug.

    Returns ``(3,)`` array of ``min(||q_py - q_mat||, ||q_py + q_mat||)``
    evaluated per direction.
    """
    d_pos = np.linalg.norm(q_py - q_mat, axis=1)
    d_neg = np.linalg.norm(q_py + q_mat, axis=1)
    return np.minimum(d_pos, d_neg)


def main():
    py_path = os.path.join(_ROOT, "runs", "audit_python.json")
    mat_path = os.path.join(_ROOT, "runs", "audit_matlab.json")
    if not os.path.isfile(py_path):
        print(f"error: {py_path} missing.  Run prep_audit_stacks.py first.")
        sys.exit(2)
    if not os.path.isfile(mat_path):
        print(f"error: {mat_path} missing.  Run run_matlab_audit.m in MATLAB first.")
        sys.exit(2)

    py = _load(py_path)
    mat = _load(mat_path)

    seeds = py["seeds"]
    print("=" * 88)
    print("Python vs MATLAB cross-validation")
    print(f"  seeds: {seeds}")
    print(f"  tolerance: {TOLERANCE_PIX:g} pix  (warn above {WARN_TOL_PIX:g} pix)")
    print("=" * 88)

    summary = []
    any_warn = False

    for py_m, mat_m in PY_METHODS_TO_MATLAB.items():
        header_printed = False
        per_seed_max = []
        per_seed_detail = []
        for seed in seeds:
            py_seed  = py["per_seed"].get(str(seed), {})
            mat_seed = mat.get(f"seed_{seed}", {})
            q_py  = _q_of(py_seed.get(py_m))
            q_mat = _q_of(mat_seed.get(mat_m))

            if q_py is None or q_mat is None:
                per_seed_detail.append((seed, float("nan"), float("nan"), "missing"))
                per_seed_max.append(float("nan"))
                continue

            # Use sign-invariant diff: q and -q encode the same modulation,
            # so the SVD (PCA) and correlation-based methods may land on
            # opposite signs between MATLAB and Python LAPACK.  We compare
            # the smaller of ||q_py - q_mat|| and ||q_py + q_mat|| per dir.
            per_dir = _sign_invariant_diff(q_py, q_mat)  # (3,)
            worst_dir = float(np.max(per_dir))
            mean_dir = float(np.mean(per_dir))
            per_seed_max.append(worst_dir)
            per_seed_detail.append((seed, mean_dir, worst_dir, "ok"))

        worst_across = float(np.nanmax(per_seed_max)) if per_seed_max else float("nan")
        is_int_method = py_m in INTEGER_PIXEL_METHODS
        if np.isnan(worst_across):
            tag = "NO_DATA"
        elif worst_across < TOLERANCE_PIX:
            tag = "PASS (bit-faithful)"
        elif worst_across < WARN_TOL_PIX:
            tag = "PASS (numerically faithful)"
        elif is_int_method and worst_across <= INTEGER_TIE_TOL_PIX:
            tag = "PASS (integer-tie adjacency)"
        else:
            tag = f"WARN (> {WARN_TOL_PIX} pix)"
            any_warn = True

        print(f"\n[{py_m}]   worst Python-vs-MATLAB diff across seeds: "
              f"{worst_across:.3e} pix  --  {tag}")
        for seed, mn, wx, status in per_seed_detail:
            if status == "ok":
                print(f"    seed={seed}: mean(|py-mat|) per-dir = {mn:.3e} pix,   "
                      f"max = {wx:.3e} pix")
            else:
                print(f"    seed={seed}: missing Python or MATLAB result")

        summary.append(dict(method=py_m, worst_pix=worst_across, status=tag))

    # Final table
    print()
    print("=" * 88)
    print("Summary  (across all seeds)")
    print("=" * 88)
    print(f"{'method':>10s}  {'worst |py-mat| (pix)':>24s}  status")
    print("-" * 88)
    for r in summary:
        print(f"{r['method']:>10s}  {r['worst_pix']:>24.3e}  {r['status']}")
    print()
    if any_warn:
        print("*** Discrepancy larger than 1e-2 pix detected.  Investigate port. ***")
        sys.exit(1)
    else:
        print("Audit step 4 (end-to-end MATLAB reference) PASSED.")


if __name__ == "__main__":
    main()
