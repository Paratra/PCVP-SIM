"""Search seeds for a 256x256 microtubule SIM stack where only PCVP succeeds.

For each candidate seed, simulate a clean SIM stack at the requested
resolution-enhancement factor, peak-normalise to 255, add wgn at the
requested dBW, then run all four estimators and check the per-direction
mean q error.  Stop at the first seed where

    PCVP_err  <  pcvp_max_err  (default 1.0 px)
  AND
    PCA_err   >  other_min_err (default 10.0 px)
  AND
    COR_err   >  other_min_err
  AND
    FlexSIM_err > other_min_err

When a hit is found, write ``stack_noisy.tif`` and a sibling
``manifest.json`` into ``--out-dir`` in the same format used by
``run_resolution_sweep.py`` so that ``plot_score_maps_3d.py`` can be
pointed at it directly.

Usage::

    python scripts/find_pcvp_only_case.py
        # defaults: dBW=34, RE=1.8, 256x256, seeds 0..199

    python scripts/find_pcvp_only_case.py --dbw 30 --re 1.6
    python scripts/find_pcvp_only_case.py --pcvp-max-err 0.5 --other-min-err 20
    python scripts/find_pcvp_only_case.py --seed-start 200 --seed-end 500
        # widen the search if no hit in the first batch
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import tifffile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack
from baselines import run_baseline


METHODS = ["pcvp", "pca", "cor", "flexsim"]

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
PEAK_NORMALISATION = 255.0


def wgn(shape, dBW: float, rng: np.random.Generator) -> np.ndarray:
    sigma = 10.0 ** (float(dBW) / 20.0)
    return rng.normal(0.0, sigma, size=shape).astype(np.float64)


def q_true_from_meta(meta: Dict[str, Any]) -> np.ndarray:
    Hm = int(meta["H"]); Wm = int(meta["W"])
    dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k * np.sin(th) * Hm * dx, k * np.cos(th) * Wm * dx], axis=-1)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--dbw", type=float, default=34.0)
    ap.add_argument("--re",  type=float, default=1.8,
                    help="Resolution-enhancement factor (eta = RE - 1).")
    ap.add_argument("--size", type=int, default=256, help="Square stack side H=W.")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end",   type=int, default=200,
                    help="Exclusive upper bound on seeds.")
    ap.add_argument("--pcvp-max-err",  type=float, default=1.0,
                    help="PCVP must have mean q err below this (pixels).")
    ap.add_argument("--other-min-err", type=float, default=10.0,
                    help="PCA / COR / FlexSIM must all exceed this (pixels).")
    ap.add_argument("--out-dir", default=None,
                    help="Where to drop stack_noisy.tif + manifest.json. "
                         "Default: runs/scout_re<RE>_dBW<dBW>_pcvp_only/")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(
        _ROOT, "runs",
        f"scout_re{args.re:.1f}_dBW{int(args.dbw)}_pcvp_only",
    )
    H = W = int(args.size)
    eta = float(args.re) - 1.0
    print(f"[scout] target: dBW={args.dbw}  RE={args.re}  H=W={H}")
    print(f"[scout] criteria: PCVP_err < {args.pcvp_max_err} px  AND  "
          f"all of (PCA, COR, FlexSIM)_err > {args.other_min_err} px")
    print(f"[scout] scanning seeds {args.seed_start}..{args.seed_end - 1}")

    t_start = time.time()
    hit_seed = None
    hit_errs: Dict[str, float] = {}
    hit_stack = None
    hit_meta = None

    for seed in range(int(args.seed_start), int(args.seed_end)):
        p = SimParams(**{
            **BASE_PARAMS, "H": H, "W": W,
            "obj_seed": int(seed), "eta": eta,
        })
        stack_clean, meta, *_ = simulate_stack(p)
        peak = float(np.max(np.abs(stack_clean)))
        if peak <= 0:
            continue
        stack_scaled = stack_clean * (PEAK_NORMALISATION / peak)
        rng = np.random.default_rng(int(seed) * 1000 + int(args.dbw))
        stack_noisy = stack_scaled + wgn(stack_scaled.shape, args.dbw, rng)

        q_true = q_true_from_meta(meta)

        per_dir_errs: Dict[str, np.ndarray] = {}
        for m in METHODS:
            try:
                q_est = np.asarray(run_baseline(m, stack_noisy, meta), dtype=np.float64)
                per_dir_errs[m] = np.linalg.norm(q_est - q_true, axis=-1)
            except Exception:
                per_dir_errs[m] = np.full(3, float("inf"))

        # Find any single direction theta where PCVP succeeds and *all* of
        # PCA / COR / FlexSIM fail.  This is what produces a clean
        # single-figure visual comparison.
        hit_theta = None
        for th in range(3):
            if (per_dir_errs["pcvp"][th] < float(args.pcvp_max_err)
                    and per_dir_errs["pca"][th]    > float(args.other_min_err)
                    and per_dir_errs["cor"][th]    > float(args.other_min_err)
                    and per_dir_errs["flexsim"][th] > float(args.other_min_err)):
                hit_theta = th
                break

        if not args.quiet:
            line = (f"  seed {seed:4d}  "
                    + "  ".join(
                        f"{m}=[" + ",".join(f"{e:6.2f}" for e in per_dir_errs[m]) + "]"
                        for m in METHODS))
            print(line, flush=True)

        if hit_theta is not None:
            hit_seed = seed
            hit_errs = {m: float(per_dir_errs[m][hit_theta]) for m in METHODS}
            hit_stack = stack_noisy
            hit_meta = meta
            print(f"  -> hit on seed {seed}, theta {hit_theta}")
            break

    elapsed = time.time() - t_start
    if hit_seed is None:
        raise SystemExit(
            f"\n[scout] no qualifying seed in [{args.seed_start}, {args.seed_end}) "
            f"after {elapsed:.1f}s.  Try a wider --seed-end, relax "
            f"--other-min-err / tighten --pcvp-max-err, or change --dbw / --re."
        )

    print(f"\n[scout] HIT  seed={hit_seed}  theta={hit_theta}  elapsed={elapsed:.1f}s")
    for m, e in hit_errs.items():
        print(f"        {m:8s}  err(theta={hit_theta}) = {e:8.3f} px")

    # ---- Save stack + manifest in resolution_sweep format -------------------
    os.makedirs(out_dir, exist_ok=True)
    tif_path = os.path.join(out_dir, "stack_noisy.tif")
    manifest_path = os.path.join(out_dir, "manifest.json")
    tifffile.imwrite(tif_path, hit_stack.astype(np.float32),
                     photometric="minisblack")

    q_true = q_true_from_meta(hit_meta)
    manifest = {
        "re_factor":         float(args.re),
        "eta":               float(eta),
        "noise_dBW":         float(args.dbw),
        "obj_seed":          int(hit_seed),
        "H":                 int(H),
        "W":                 int(W),
        "dx_m":              float(hit_meta["dx"]),
        "lambda_em_m":       float(hit_meta["lambda_em"]),
        "lambda_ex_m":       float(hit_meta["lambda_ex"]),
        "NA_det":            float(hit_meta["NA_det"]),
        "NA_illum":          float(hit_meta["NA_illum"]),
        "contrast":          float(hit_meta.get("contrast", 0.9)),
        "k_illum_cpm":       float(hit_meta["k_illum_cpm"]),
        "fc_incoh_cpm":      float(hit_meta.get("fc_incoh", 0.0)),
        "thetas_rad":        list(hit_meta["thetas_rad"]),
        "q_true":            q_true.tolist(),
        "q_true_radius_pix": float(np.linalg.norm(q_true, axis=-1).mean()),
        "phase_offset_per_dir_rad": list(hit_meta.get(
            "phase_offset_per_dir_rad", [0.0, 0.0, 0.0])),
        "hit_theta":         int(hit_theta),
        "method_errs_px_at_hit_theta": hit_errs,
        "base_params": {k: v for k, v in BASE_PARAMS.items()
                        if not isinstance(v, np.ndarray)},
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[scout] wrote {tif_path}")
    print(f"[scout] wrote {manifest_path}")
    print(f"\n[next] visualise with:")
    print(f"  python scripts/plot_score_maps_3d.py --theta {hit_theta} \\")
    print(f"    --tif      {tif_path} \\")
    print(f"    --manifest {manifest_path}")


if __name__ == "__main__":
    main()
