"""Unified HiFi-SIM reconstruction pipeline.

For each (method, seed, dBW) in a selected grid:
    1. Re-generate the deterministic noiseless microtubule stack (same
       recipe as run_noise_sweep.py).
    2. Peak-normalise to 255, add WGN at the target dBW.
    3. Run the method's parameter estimator -> q_dy_dx.
    4. Run ``vpsim.hifi_reconstruction.hifi_reconstruct`` on the noisy
       stack at the estimated q to produce a (2H, 2W) uint8-scale image.
    5. Save the image, per-frame PNG and full stack .npz.

Output
------
runs/hifi/records.json              summary (method, seed, dBW -> file paths)
runs/hifi/img/<seed>_<dBW>_<method>.png
runs/hifi/img_npz/<seed>_<dBW>_<method>.npz
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack, estimate_q_vp
from vpsim.recon import demodulate_3dirs_3phases
from vpsim.fft_utils import build_pupil, otf_from_pupil
from vpsim.hifi_reconstruction import hifi_reconstruct
from baselines import run_baseline


METHODS = [
    "vp", "vp_ev_free", "vp_ev",
    "pca", "cor", "pop", "acr", "irt",
    "dcor", "fairsim", "flexsim",
]
# A compact grid for the figure (still generates 11 * n_seeds * n_dBW images)
DEFAULT_SEEDS = [0, 1]
DEFAULT_DBW = [16, 24, 30, 34]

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


def wgn(shape, dBW: float, rng: np.random.Generator) -> np.ndarray:
    sigma = 10.0 ** (float(dBW) / 20.0)
    return rng.normal(0.0, sigma, size=shape).astype(np.float64)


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


def run_method(name, stack, meta):
    if name == "vp":
        return _run_vp_native(stack, meta)
    return run_baseline(name, stack, meta)


def _save_png(img, path):
    """Write a (H, W) float array (scale [0, 255]) as 8-bit PNG."""
    from tifffile import imwrite
    # Use tifffile to write PNG via pillow fallback — cleanest: use imageio or PIL
    try:
        from PIL import Image
        a = np.clip(img, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(a).save(path)
    except Exception:
        # fallback to float TIFF
        imwrite(path.replace(".png", ".tif"), np.asarray(img, dtype=np.float32))


def run(seeds=None, dBW_list=None, methods=None, out_dir=None, verbose=True):
    seeds = list(seeds) if seeds is not None else DEFAULT_SEEDS
    dBW_list = list(dBW_list) if dBW_list is not None else DEFAULT_DBW
    methods = list(methods) if methods is not None else METHODS

    out_dir = out_dir or os.path.join(_ROOT, "runs", "hifi")
    img_dir = os.path.join(out_dir, "img")
    npz_dir = os.path.join(out_dir, "img_npz")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)

    records: List[Dict[str, Any]] = []
    t_start = time.time()

    # Also save a reference: HiFi reconstruction using q_true (noise-free stack).
    for seed in seeds:
        p = SimParams(**{**BASE_PARAMS, "obj_seed": int(seed)})
        stack_clean, meta, *_ = simulate_stack(p)
        peak = float(np.max(np.abs(stack_clean)))
        stack_scaled = stack_clean * (PEAK_NORMALISATION / peak)
        q_true = q_true_from_meta(meta)

        # Reference reconstruction: noise-free, ground-truth q
        ref_img = hifi_reconstruct(stack_scaled, meta, q_true)
        ref_png = os.path.join(img_dir, f"{seed}_noisefree_REF.png")
        ref_npz = os.path.join(npz_dir, f"{seed}_noisefree_REF.npz")
        _save_png(ref_img, ref_png)
        np.savez_compressed(ref_npz, img=ref_img.astype(np.float32),
                             q=q_true, seed=seed, dBW=-np.inf, method="ref_qtrue")
        if verbose:
            print(f"[seed={seed}] noise-free ref saved -> {ref_png}", flush=True)

        # Widefield reference: sum of 9 noise-free frames (upsampled 2x)
        wf = np.mean(stack_scaled.reshape(9, meta["H"], meta["W"]), axis=0)
        wf_up = np.kron(wf, np.ones((2, 2)))  # nearest-neighbor 2x upsample
        wf_up = 255.0 * wf_up / max(wf_up.max(), 1e-9)
        wf_png = os.path.join(img_dir, f"{seed}_widefield.png")
        _save_png(wf_up, wf_png)
        np.savez_compressed(
            os.path.join(npz_dir, f"{seed}_widefield.npz"),
            img=wf_up.astype(np.float32),
            q=np.full((3, 2), np.nan), seed=seed, dBW=-np.inf, method="widefield",
        )

        for dBW in dBW_list:
            rng = np.random.default_rng(int(seed) * 1000 + int(dBW))
            noise = wgn(stack_scaled.shape, dBW, rng)
            stack_noisy = stack_scaled + noise

            for m in methods:
                t0 = time.time()
                try:
                    q_est = run_method(m, stack_noisy, meta)
                    err = float(np.mean(np.linalg.norm(q_est - q_true, axis=-1)))
                    img = hifi_reconstruct(stack_noisy, meta, q_est)
                    status = "ok"
                    err_msg = None
                except Exception as e:
                    q_est = np.full((3, 2), np.nan)
                    err = float("nan")
                    img = np.full((2 * meta["H"], 2 * meta["W"]), np.nan)
                    status = "error"
                    err_msg = str(e)
                dt = time.time() - t0

                tag = f"{seed}_{int(dBW)}_{m}"
                png_path = os.path.join(img_dir, tag + ".png")
                npz_path = os.path.join(npz_dir, tag + ".npz")
                if status == "ok":
                    _save_png(img, png_path)
                    np.savez_compressed(
                        npz_path, img=img.astype(np.float32),
                        q=q_est, seed=seed, dBW=dBW, method=m,
                        q_err_mean_pix=err,
                    )
                rec = {
                    "seed": int(seed),
                    "dBW": float(dBW),
                    "method": m,
                    "png": os.path.relpath(png_path, _ROOT).replace("\\", "/"),
                    "npz": os.path.relpath(npz_path, _ROOT).replace("\\", "/"),
                    "q_est": q_est.tolist(),
                    "q_err_mean_pix": err,
                    "elapsed_s": float(dt),
                    "status": status,
                }
                if err_msg:
                    rec["error"] = err_msg
                records.append(rec)
                if verbose:
                    print(f"  seed={seed}  dBW={dBW:4.0f}  {m:11s} "
                          f"q_err={err:.4f}  ({dt:.2f}s)", flush=True)

    elapsed = time.time() - t_start
    out = {
        "config": {
            **BASE_PARAMS,
            "peak_normalisation": PEAK_NORMALISATION,
            "seeds": list(seeds),
            "dBW": list(dBW_list),
            "methods": list(methods),
            "elapsed_s": elapsed,
            "n_records": len(records),
        },
        "records": records,
    }
    json_path = os.path.join(out_dir, "records.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {json_path}  elapsed={elapsed:.1f}s  n={len(records)}",
          flush=True)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--dBW", type=float, nargs="+", default=None)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    run(seeds=args.seeds, dBW_list=args.dBW, methods=args.methods,
        out_dir=args.out, verbose=not args.quiet)


if __name__ == "__main__":
    main()
