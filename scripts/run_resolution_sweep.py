"""Resolution-enhancement sweep at fixed noise power dBW=36.

For each resolution-enhancement factor RE in [1.1, 1.2, ..., 2.0]:
  1. Generate a clean 256x256 microtubule SIM stack with
       eta = RE - 1.0
     (so the SIM-extended bandwidth is RE * fc_incoh; RE=2.0 is the
     classical 2-beam SIM maximum, RE=1.1 is near-widefield).
  2. Peak-normalise to 255 and add wgn at dBW=36.
  3. Run the four wavevector estimators (PCVP, COR, PCA, FlexSIM) on the
     noisy stack -> per-method q_est.
  4. CORA-Recon the noisy stack at each method's q_est -> 512x512 SR image.
  5. Save:
       stack_clean.tif       9 x 256 x 256 float32, the simulator output
                              before noise (peak-normalised to 255).
       stack_noisy.tif       9 x 256 x 256 float32, post-wgn input to all
                              estimators / reconstruction calls.
       object_truth.tif      256 x 256 float32, the underlying phantom.
       otf_detection_256.tif 256 x 256 float32, native-grid incoherent OTF
                              (Re(OTF); imag is numerical noise).
       otf_detection_512.tif 512 x 512 float32, 2x-grid OTF used by
                              CORA-Recon internally for Wiener fusion.
       recon_<method>.tif    512 x 512 float32, CORA reconstruction at the
                              named method's q_est.
       manifest.json         q_true, per-method q_est / errors, file paths.

Top-level ``runs/resolution_sweep/all_re_summary.json`` collects every
per-RE manifest in one place.

Reproducibility: object seed = 0, noise RNG = default_rng(int(NOISE_DBW)),
identical to ``run_noise_sweep.py``.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import tifffile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack
from vpsim.cora_recon import cora_reconstruct
from vpsim.fft_utils import build_pupil, otf_from_pupil
from baselines import run_baseline


# ---------------------------------------------------------------------------
# Sweep configuration
# ---------------------------------------------------------------------------

METHODS = ["pcvp", "cor", "pca", "flexsim"]
RE_LIST = [round(1.1 + 0.1 * i, 2) for i in range(10)]   # 1.1, 1.2, ..., 2.0
NOISE_DBW = 36.0
SEED = 0
H = W = 256

PEAK_NORMALISATION = 255.0

BASE_PARAMS = dict(
    dx=135e-9,
    lambda_ex=525e-9, lambda_em=525e-9,
    NA_illum=0.8, NA_det=0.8,
    n_angles=3, n_phases=3,
    Iph=5000.0, contrast=0.9,
    phantom="microtubules",
    add_poisson=False,
    background=0.0,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def wgn(shape, dBW: float, rng: np.random.Generator) -> np.ndarray:
    """MATLAB ``wgn(m, n, dBW, 1, 'dBW')``: sigma = 10**(dBW/20)."""
    sigma = 10.0 ** (float(dBW) / 20.0)
    return rng.normal(0.0, sigma, size=shape).astype(np.float64)


def q_true_from_meta(meta: Dict[str, Any]) -> np.ndarray:
    """Ground-truth wavevectors in pixel units (matches run_noise_sweep.py)."""
    Hm = int(meta["H"])
    Wm = int(meta["W"])
    dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k * np.sin(th) * Hm * dx, k * np.cos(th) * Wm * dx], axis=-1)


def _save_tiff(path: str, arr: np.ndarray, dtype=np.float32) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tifffile.imwrite(path, np.asarray(arr, dtype=dtype), photometric="minisblack")


# ---------------------------------------------------------------------------
# Per-RE runner
# ---------------------------------------------------------------------------

def run_for_re(re_factor: float, out_dir: str, verbose: bool = True) -> Dict[str, Any]:
    """Generate stack + run 4 estimators + 4 CORA reconstructions for one RE."""
    os.makedirs(out_dir, exist_ok=True)
    eta = float(re_factor) - 1.0

    # ---- 1. Simulate clean stack ------------------------------------------
    p = SimParams(**{**BASE_PARAMS, "H": H, "W": W, "obj_seed": SEED, "eta": eta})
    sim_out = simulate_stack(p)
    stack_clean, meta, P_native, PSF_native, OTF_native, _phase_map, _pupil_mask, obj = sim_out

    # ---- 2. Peak-normalise + add wgn --------------------------------------
    peak = float(np.max(np.abs(stack_clean)))
    if peak <= 0:
        raise RuntimeError(f"Empty clean stack at RE={re_factor}")
    stack_scaled = stack_clean * (PEAK_NORMALISATION / peak)
    rng = np.random.default_rng(int(NOISE_DBW))
    noise = wgn(stack_scaled.shape, NOISE_DBW, rng)
    stack_noisy = stack_scaled + noise

    # ---- 3. Build the expanded 2x OTF (matches CORA-Recon internal grid) --
    H2, W2 = 2 * H, 2 * W
    P_2x, _, _, _ = build_pupil(
        H2, W2, float(p.dx) / 2.0, float(p.NA_det), float(p.lambda_em),
        dict(p.zernike_coeffs or {}),
    )
    OTF_2x, _ = otf_from_pupil(P_2x)

    # ---- 4. Run each estimator + CORA reconstruction ----------------------
    q_true = q_true_from_meta(meta)
    methods_info: Dict[str, Any] = {}

    for m in METHODS:
        t0 = time.time()
        try:
            q_est = np.asarray(run_baseline(m, stack_noisy, meta), dtype=np.float64)
        except Exception as e:
            q_est = np.full((3, 2), np.nan)
            methods_info[m] = {"q_est_error": str(e)}

        try:
            recon = cora_reconstruct(stack_noisy, meta, q_est)
            recon_path = os.path.join(out_dir, f"recon_{m}.tif")
            _save_tiff(recon_path, recon, dtype=np.float32)
        except Exception as e:
            recon_path = None
            recon_err = str(e)
        else:
            recon_err = None

        dt = time.time() - t0
        err = np.linalg.norm(q_est - q_true, axis=-1) if np.all(np.isfinite(q_est)) else np.full(3, np.nan)

        info = {
            "q_est": q_est.tolist(),
            "q_err_per_dir_pix": err.tolist(),
            "q_err_mean_pix": float(np.nanmean(err)),
            "recon_path": recon_path,
            "elapsed_s": float(dt),
        }
        if recon_err is not None:
            info["recon_error"] = recon_err
        methods_info[m] = info
        if verbose:
            print(f"  {m:10s}  q_err = {info['q_err_mean_pix']:.4f} px  ({dt:.1f}s)",
                  flush=True)

    # ---- 5. Save raw stacks, object, OTFs ---------------------------------
    _save_tiff(os.path.join(out_dir, "stack_clean.tif"), stack_scaled, dtype=np.float32)
    _save_tiff(os.path.join(out_dir, "stack_noisy.tif"), stack_noisy, dtype=np.float32)
    _save_tiff(os.path.join(out_dir, "object_truth.tif"), obj, dtype=np.float32)
    # OTFs are complex; only the magnitude / real part is meaningful for the
    # incoherent imaging system.  Save real-part (matches CORA's
    # ``np.real(H_otf_2x).astype(np.float64)`` extraction).
    _save_tiff(os.path.join(out_dir, "otf_detection_256.tif"),
               np.real(OTF_native), dtype=np.float32)
    _save_tiff(os.path.join(out_dir, "otf_detection_512.tif"),
               np.real(OTF_2x), dtype=np.float32)

    # ---- 6. Per-RE manifest -----------------------------------------------
    manifest = {
        "re_factor":         float(re_factor),
        "eta":               float(eta),
        "noise_dBW":         float(NOISE_DBW),
        "obj_seed":          int(SEED),
        "H":                 int(H),
        "W":                 int(W),
        "dx_m":              float(p.dx),
        "lambda_em_m":       float(p.lambda_em),
        "lambda_ex_m":       float(p.lambda_ex),
        "NA_det":            float(p.NA_det),
        "NA_illum":          float(p.NA_illum),
        "contrast":          float(p.contrast),
        "k_illum_cpm":       float(meta["k_illum_cpm"]),
        "fc_incoh_cpm":      float(meta["fc_incoh"]),
        "thetas_rad":        list(meta["thetas_rad"]),
        "q_true":            q_true.tolist(),
        "q_true_radius_pix": float(np.linalg.norm(q_true, axis=-1).mean()),
        "methods":           methods_info,
        "files": {
            "stack_clean":       "stack_clean.tif",
            "stack_noisy":       "stack_noisy.tif",
            "object_truth":      "object_truth.tif",
            "otf_detection_256": "otf_detection_256.tif",
            "otf_detection_512": "otf_detection_512.tif",
        },
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_ROOT, "runs", "resolution_sweep"),
                    help="Output base directory.")
    ap.add_argument("--re", type=float, nargs="+", default=None,
                    help=f"Override RE list (default: {RE_LIST}).")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    re_list = list(args.re) if args.re else list(RE_LIST)
    os.makedirs(args.out, exist_ok=True)
    summary: List[Dict[str, Any]] = []
    t_start = time.time()

    for re_factor in re_list:
        re_factor = round(float(re_factor), 2)
        re_dir = os.path.join(args.out, f"re_{re_factor:.1f}")
        if not args.quiet:
            print(f"=== RE = {re_factor:.2f}  (eta = {re_factor - 1:.2f})  -> {re_dir}",
                  flush=True)
        m = run_for_re(re_factor, re_dir, verbose=not args.quiet)
        summary.append({
            "re_factor": float(re_factor),
            "dir":       os.path.relpath(re_dir, args.out),
            "q_true_radius_pix": m["q_true_radius_pix"],
            "methods": {
                k: {
                    "q_err_mean_pix": v.get("q_err_mean_pix", float("nan")),
                    "q_err_per_dir_pix": v.get("q_err_per_dir_pix", [float("nan")] * 3),
                }
                for k, v in m["methods"].items()
            },
        })

    elapsed = time.time() - t_start
    with open(os.path.join(args.out, "all_re_summary.json"), "w") as f:
        json.dump({
            "config": {
                "re_list":     re_list,
                "noise_dBW":   NOISE_DBW,
                "seed":        SEED,
                "H":           H, "W": W,
                "base_params": {k: v for k, v in BASE_PARAMS.items()
                                 if not isinstance(v, np.ndarray)},
                "elapsed_s":   elapsed,
            },
            "runs": summary,
        }, f, indent=2)
    print(f"[resolution_sweep] wrote {args.out}/all_re_summary.json"
          f"   elapsed = {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
