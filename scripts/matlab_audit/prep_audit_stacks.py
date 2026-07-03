"""Step 1 of MATLAB audit: generate deterministic noiseless SIM stacks and
save Python-side reference outputs.

Produces
--------
data/audit/stack_seed_<N>.mat
    MATLAB-readable .mat file with:
      Iraw      - (H, W, 9) double, the peak-normalised noiseless stack
                  (identical to what ``scripts/audit_noiseless.py`` feeds to
                  each Python method)
      q_true    - (3, 2) double, ground-truth wavevectors (dy, dx) pixels
      meta      - struct with H, W, dx_nm, lambda_nm, NA, eta, contrast,
                  Iph, nrDirs, nrPhases, peak_normalisation
      thetas    - (3,) double, ground-truth orientation angles (rad)

runs/audit_python.json
    Python-side method outputs on the same stacks. Schema::
      {
        "config": {...},
        "seeds":  [0, 1, 2],
        "methods": [...],
        "per_seed": {
          "<seed>": {
            "q_true": [[...], [...], [...]],
            "thetas_rad": [...],
            "<method>": {
              "q_est": [[qy0, qx0], [qy1, qx1], [qy2, qx2]],
              "err_per_dir": [e0, e1, e2]
            }
          }
        }
      }

The comparison step (``compare_matlab_python.py``) will use these values
and the MATLAB output to compute Python-vs-MATLAB diffs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict

import numpy as np
from scipy.io import savemat

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack, estimate_q_vp
from vpsim.recon import demodulate_3dirs_3phases
from vpsim.fft_utils import build_pupil, otf_from_pupil
from baselines import run_baseline


# Keep this list in sync with scripts/audit_noiseless.py.
# Default list: registry-active methods.  PCVP replaces the legacy
# ``vp_ev_free`` key.  POP / ACR / IRT are integer-pixel on q but useful
# for phase-accuracy comparison.  Uncomment entries below to audit
# disabled methods after re-enabling them in ``baselines/api.py``.
METHODS = [
    # Sub-pixel q estimators
    "pcvp", "pca", "cor", "fairsim", "flexsim",
    # Integer-pixel / phase estimators
    "pop", "acr", "irt",
]
# DISABLED (will raise unless re-enabled):
# METHODS += ["vp", "vp_ev_free", "vp_ev", "dcor"]

SEEDS = [0, 1, 2]

BASE_PARAMS = dict(
    H=256, W=256, dx=135e-9,
    lambda_ex=525e-9, lambda_em=525e-9,
    NA_illum=0.8, NA_det=0.8,
    eta=0.85,
    n_angles=3, n_phases=3,
    Iph=5000.0, contrast=0.9,
    phantom="microtubules",
    add_poisson=False, background=0.0,
)

PEAK_NORMALISATION = 255.0


def q_true_from_meta(meta: Dict[str, Any]) -> np.ndarray:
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
    out_dir_mat = os.path.join(_ROOT, "data", "audit")
    out_dir_runs = os.path.join(_ROOT, "runs")
    os.makedirs(out_dir_mat, exist_ok=True)
    os.makedirs(out_dir_runs, exist_ok=True)

    per_seed: Dict[str, Any] = {}

    for seed in SEEDS:
        p = SimParams(**{**BASE_PARAMS, "obj_seed": int(seed)})
        stack_clean, meta, *_ = simulate_stack(p)
        peak = float(np.max(np.abs(stack_clean)))
        if peak <= 0:
            raise RuntimeError(f"Empty clean stack for seed={seed}")
        Iraw = stack_clean * (PEAK_NORMALISATION / peak)   # double, (9, H, W)
        q_true = q_true_from_meta(meta)

        # Save MATLAB-readable .mat.  Reshape to (H, W, 9) -- MATLAB's column-
        # major vs. numpy's row-major axis ordering: for 2D slices we want
        # each Iraw_mat(:,:,k) to equal Iraw[k, :, :] on the Python side, so we
        # transpose axes to (H, W, N) and let scipy.io.savemat handle the layout.
        Iraw_mat = np.transpose(Iraw, (1, 2, 0))   # (H, W, 9)

        mat_payload = {
            "Iraw":    np.asarray(Iraw_mat, dtype=np.float64),
            "q_true":  np.asarray(q_true, dtype=np.float64),   # (3, 2) pixels
            "thetas":  np.asarray(meta["thetas_rad"], dtype=np.float64),
            "meta": {
                "H":                   int(meta["H"]),
                "W":                   int(meta["W"]),
                "dx_nm":               float(meta["dx"]) * 1e9,
                "lambda_nm":           float(meta["lambda_em"]) * 1e9,
                "NA":                  float(meta["NA_det"]),
                "eta":                 float(BASE_PARAMS["eta"]),
                "contrast":            float(BASE_PARAMS["contrast"]),
                "Iph":                 float(BASE_PARAMS["Iph"]),
                "nrDirs":              int(meta.get("n_angles", 3)),
                "nrPhases":            int(meta.get("n_phases", 3)),
                "peak_normalisation":  float(PEAK_NORMALISATION),
                "phantom":             str(BASE_PARAMS["phantom"]),
                "seed":                int(seed),
            },
        }
        mat_path = os.path.join(out_dir_mat, f"stack_seed_{seed}.mat")
        savemat(mat_path, mat_payload, do_compression=True)
        print(f"wrote {mat_path}  (Iraw shape = {Iraw_mat.shape})")

        # Run all Python methods on the same stack  (shape (9, H, W))
        seed_record: Dict[str, Any] = {
            "q_true":     q_true.tolist(),
            "thetas_rad": [float(x) for x in meta["thetas_rad"]],
        }
        for m in METHODS:
            t0 = time.time()
            try:
                q_est = run_one(m, Iraw, meta)
                err = np.linalg.norm(q_est - q_true, axis=-1)
                seed_record[m] = {
                    "q_est":       q_est.tolist(),
                    "err_per_dir": err.tolist(),
                    "err_mean":    float(np.mean(err)),
                    "elapsed_s":   float(time.time() - t0),
                }
            except Exception as e:
                seed_record[m] = {"error": str(e)}
            print(f"    [py][seed={seed}] {m:12s} "
                  f"err={seed_record[m].get('err_mean', float('nan')):.6f}  "
                  f"t={time.time()-t0:.2f}s")
        per_seed[str(seed)] = seed_record

    payload = {
        "config":   {k: v for k, v in BASE_PARAMS.items()},
        "peak_normalisation": PEAK_NORMALISATION,
        "seeds":    SEEDS,
        "methods":  METHODS,
        "per_seed": per_seed,
    }
    py_out = os.path.join(out_dir_runs, "audit_python.json")
    with open(py_out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote {py_out}")
    print("\nNext step: open MATLAB, cd to scripts/matlab_audit, run:  run_matlab_audit")


if __name__ == "__main__":
    main()
