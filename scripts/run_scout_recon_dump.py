"""Run PCVP / PCA / COR / FlexSIM on a scout sample and dump
stitched frequency-domain spectra + reconstructed images as TIFFs.

Inputs:
    runs/scout_re1.95_dBW34_perdir/stack_noisy.tif
    runs/scout_re1.95_dBW34_perdir/manifest.json

Outputs (in --out-dir, default = <scout>/recon_dump/):
    <method>_fft_final_real.tif       (2N,2N) float32, Re(fft_final)
    <method>_fft_final_imag.tif       (2N,2N) float32, Im(fft_final)
    <method>_fft_final_logmag.tif     (2N,2N) float32, log10(|fft_final|+eps)
    <method>_recon.tif                (2N,2N) float32, reconstructed image
    <method>_q_est.json               per-direction q + q-err in pixels

A reference reconstruction at q_true is also written as ``qtrue_*``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import tifffile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack
from vpsim.cora_recon import cora_reconstruct
from baselines import run_baseline


METHODS = ["pcvp", "pca", "cor", "flexsim"]

SIM_BASE = dict(
    dx=135e-9,
    lambda_ex=525e-9, lambda_em=525e-9,
    NA_illum=0.8, NA_det=0.8,
    n_angles=3, n_phases=3,
    Iph=5000.0, contrast=0.9,
    phantom="microtubules",
    add_poisson=False,
    background=0.0,
)
PEAK_NORMALISATION = 255.0


def _wgn(shape, dBW, rng):
    sigma = 10.0 ** (float(dBW) / 20.0)
    return rng.normal(0.0, sigma, size=shape).astype(np.float64)


def _q_true_from_meta(meta):
    H = int(meta["H"]); W = int(meta["W"]); dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k * np.sin(th) * H * dx,
                     k * np.cos(th) * W * dx], axis=-1)


def simulate_scout(out_dir: str, re: float, dbw: float,
                   seed: int, size: int) -> None:
    """Generate a fresh noisy stack + manifest in scout format."""
    os.makedirs(out_dir, exist_ok=True)
    H = W = int(size)
    eta = float(re) - 1.0
    p = SimParams(**{**SIM_BASE, "H": H, "W": W,
                     "obj_seed": int(seed), "eta": eta})
    stack_clean, meta, *_ = simulate_stack(p)
    peak = float(np.max(np.abs(stack_clean)))
    if peak <= 0:
        raise RuntimeError("clean stack has zero peak; bad seed?")
    stack_scaled = stack_clean * (PEAK_NORMALISATION / peak)
    rng = np.random.default_rng(int(seed) * 1000 + int(dbw))
    stack_noisy = stack_scaled + _wgn(stack_scaled.shape, dbw, rng)

    q_true = _q_true_from_meta(meta)
    tifffile.imwrite(os.path.join(out_dir, "stack_noisy.tif"),
                     stack_noisy.astype(np.float32),
                     photometric="minisblack")
    manifest = {
        "re_factor":   float(re),
        "eta":         float(eta),
        "noise_dBW":   float(dbw),
        "obj_seed":    int(seed),
        "H": int(H), "W": int(W),
        "dx_m":        float(meta["dx"]),
        "lambda_em_m": float(meta["lambda_em"]),
        "lambda_ex_m": float(meta["lambda_ex"]),
        "NA_det":      float(meta["NA_det"]),
        "NA_illum":    float(meta["NA_illum"]),
        "contrast":    float(meta.get("contrast", 0.9)),
        "k_illum_cpm": float(meta["k_illum_cpm"]),
        "fc_incoh_cpm": float(meta.get("fc_incoh", 0.0)),
        "thetas_rad":  list(meta["thetas_rad"]),
        "q_true":      q_true.tolist(),
        "q_true_radius_pix": float(np.linalg.norm(q_true, axis=-1).mean()),
        "phase_offset_per_dir_rad": list(meta.get(
            "phase_offset_per_dir_rad", [0.0, 0.0, 0.0])),
        "base_params": {k: v for k, v in SIM_BASE.items()
                        if not isinstance(v, np.ndarray)},
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[sim] wrote stack + manifest to {out_dir}")


def manifest_to_meta(manifest: dict) -> dict:
    """Translate the scout manifest keys to the meta-dict layout expected
    by hifi_reconstruct / run_baseline."""
    bp = manifest.get("base_params", {})
    return {
        "H":         int(manifest["H"]),
        "W":         int(manifest["W"]),
        "dx":        float(manifest["dx_m"]),
        "lambda_em": float(manifest["lambda_em_m"]),
        "lambda_ex": float(manifest["lambda_ex_m"]),
        "NA_det":    float(manifest["NA_det"]),
        "NA_illum":  float(manifest["NA_illum"]),
        "contrast":  float(manifest.get("contrast", 0.9)),
        "k_illum_cpm": float(manifest["k_illum_cpm"]),
        "fc_incoh":  float(manifest.get("fc_incoh_cpm", 0.0)),
        "thetas_rad": list(manifest["thetas_rad"]),
        "n_angles":  int(bp.get("n_angles", 3)),
        "n_phases":  int(bp.get("n_phases", 3)),
    }


def save_tif(path: str, arr: np.ndarray) -> None:
    tifffile.imwrite(path, np.asarray(arr, dtype=np.float32),
                     photometric="minisblack")


def dump_one(tag: str, stack: np.ndarray, meta: dict, q: np.ndarray,
             q_true: np.ndarray, out_dir: str, verbose: bool = True):
    t0 = time.time()
    img, inter = cora_reconstruct(stack, meta, q, return_intermediates=True)
    dt = time.time() - t0

    S = inter["S"]
    Y_sum = inter["Y_sum"]
    real_path = os.path.join(out_dir, f"{tag}_S_real.tif")
    imag_path = os.path.join(out_dir, f"{tag}_S_imag.tif")
    logm_path = os.path.join(out_dir, f"{tag}_S_logmag.tif")
    ystitched_logm = os.path.join(out_dir, f"{tag}_Ysum_logmag.tif")
    recon_path = os.path.join(out_dir, f"{tag}_recon.tif")

    save_tif(real_path, np.real(S))
    save_tif(imag_path, np.imag(S))
    save_tif(logm_path, np.log10(np.abs(S) + 1e-12))
    save_tif(ystitched_logm, np.log10(np.abs(Y_sum) + 1e-12))
    save_tif(recon_path, img)

    q_err = (np.linalg.norm(q - q_true, axis=-1)
             if q_true is not None else None)
    q_err_list = (q_err.tolist() if q_err is not None else None)
    meta_json = {
        "tag": tag,
        "q_est_dy_dx": q.tolist(),
        "q_true_dy_dx": (q_true.tolist() if q_true is not None else None),
        "q_err_per_dir_pix": q_err_list,
        "q_err_mean_pix": (float(np.mean(q_err)) if q_err is not None
                            else None),
        "elapsed_s": float(dt),
        "S_shape": list(S.shape),
        "recon_shape": list(img.shape),
    }
    with open(os.path.join(out_dir, f"{tag}_q_est.json"), "w") as f:
        json.dump(meta_json, f, indent=2)

    if verbose:
        if q_err is not None:
            print(f"[{tag:7s}] q_err = "
                  f"[{', '.join(f'{e:.4f}' for e in q_err)}]"
                  f"  mean={np.mean(q_err):.4f} px   ({dt:.2f}s)",
                  flush=True)
        else:
            print(f"[{tag:7s}] done   ({dt:.2f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scout-dir", default=os.path.join(
        _ROOT, "runs", "scout_re1.95_dBW34_perdir"))
    ap.add_argument("--out-dir", default=None,
        help="Default: <scout-dir>/recon_dump/")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--no-ref", action="store_true",
        help="Skip the q_true reference reconstruction.")
    ap.add_argument("--simulate", action="store_true",
        help="Generate fresh scout data at --re / --dbw / --seed / --size "
             "before running recon. The new directory is "
             "runs/sim_re<RE>_dBW<dBW>_seed<S>_n<N>/ unless --scout-dir "
             "is given explicitly.")
    ap.add_argument("--re",   type=float, default=1.95)
    ap.add_argument("--dbw",  type=float, default=10.0)
    ap.add_argument("--seed", type=int,   default=0)
    ap.add_argument("--size", type=int,   default=256)
    args = ap.parse_args()

    if args.simulate:
        default_sim_dir = os.path.join(
            _ROOT, "runs",
            f"sim_re{args.re:.2f}_dBW{int(args.dbw)}_seed{int(args.seed)}_n{int(args.size)}",
        )
        scout_dir = os.path.abspath(args.scout_dir
                                    if args.scout_dir
                                    and args.scout_dir != os.path.join(
                                        _ROOT, "runs",
                                        "scout_re1.95_dBW34_perdir")
                                    else default_sim_dir)
        simulate_scout(scout_dir,
                       re=args.re, dbw=args.dbw,
                       seed=args.seed, size=args.size)
    else:
        scout_dir = os.path.abspath(args.scout_dir)
    out_dir = args.out_dir or os.path.join(scout_dir, "recon_dump")
    os.makedirs(out_dir, exist_ok=True)

    tif_path = os.path.join(scout_dir, "stack_noisy.tif")
    manifest_path = os.path.join(scout_dir, "manifest.json")
    print(f"[scout] reading  {tif_path}")
    print(f"[scout] reading  {manifest_path}")
    print(f"[scout] writing  {out_dir}")

    stack = tifffile.imread(tif_path).astype(np.float64)
    if stack.ndim != 3:
        raise SystemExit(f"stack must be 3D (F,H,W); got {stack.shape}")
    with open(manifest_path) as f:
        manifest = json.load(f)

    meta = manifest_to_meta(manifest)
    q_true = np.asarray(manifest["q_true"], dtype=np.float64)
    print(f"[scout] stack shape = {stack.shape}, q_true norms = "
          f"{np.linalg.norm(q_true, axis=-1).tolist()}")

    # Reference: hifi at q_true
    if not args.no_ref:
        dump_one("qtrue", stack, meta, q_true,
                 q_true=q_true, out_dir=out_dir)

    # Each method
    for m in args.methods:
        try:
            q_est = np.asarray(run_baseline(m, stack, meta),
                                dtype=np.float64)
        except Exception as e:
            print(f"[{m}] estimator failed: {e}", flush=True)
            continue
        dump_one(m, stack, meta, q_est, q_true=q_true, out_dir=out_dir)

    print(f"\n[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
