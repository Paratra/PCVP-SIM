"""Parallel CORA-Recon pipeline that reuses the q-estimates already computed
by ``scripts/run_hifi_recon.py``.

Reads:  runs/hifi/records.json   (provides per-(method, seed, dBW) q_est)
Writes: runs/cora/records.json
        runs/cora/img_npz/<seed>_<dBW>_<method>.npz
        runs/cora/img/<seed>_<dBW>_<method>.png
        runs/cora/img_npz/<seed>_noisefree_REF.npz
        runs/cora/img_npz/<seed>_widefield.npz

The script is deliberately **separate** from ``run_hifi_recon.py`` -- they
share only ``vpsim`` modules and the (deterministic) simulator. CORA never
calls into HiFi, and vice-versa.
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

from vpsim import SimParams, simulate_stack
from vpsim.cora_recon import cora_reconstruct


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


def wgn(shape, dBW, rng):
    sigma = 10.0 ** (float(dBW) / 20.0)
    return rng.normal(0.0, sigma, size=shape).astype(np.float64)


def q_true_from_meta(meta):
    H = int(meta["H"]); W = int(meta["W"]); dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k * np.sin(th) * H * dx, k * np.cos(th) * W * dx], axis=-1)


def _save_png(img: np.ndarray, path: str) -> None:
    try:
        from PIL import Image
        a = np.clip(img, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(a).save(path)
    except Exception:
        from tifffile import imwrite
        imwrite(path.replace(".png", ".tif"), np.asarray(img, dtype=np.float32))


def main():
    src_records = os.path.join(_ROOT, "runs", "hifi", "records.json")
    if not os.path.isfile(src_records):
        print(f"ERROR: {src_records} not found. Run run_hifi_recon.py first.")
        sys.exit(1)
    with open(src_records, "r") as f:
        src = json.load(f)
    src_recs = src["records"]
    seeds = sorted({int(r["seed"]) for r in src_recs})
    dBWs  = sorted({int(r["dBW"])  for r in src_recs})
    methods = sorted({r["method"] for r in src_recs})

    out_dir = os.path.join(_ROOT, "runs", "cora")
    img_dir = os.path.join(out_dir, "img")
    npz_dir = os.path.join(out_dir, "img_npz")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)

    new_recs: List[Dict[str, Any]] = []
    t_start = time.time()

    # Per-seed: reference (q_true on noise-free stack) and widefield
    for seed in seeds:
        p = SimParams(**{**BASE_PARAMS, "obj_seed": int(seed)})
        stack_clean, meta, *_ = simulate_stack(p)
        peak = float(np.max(np.abs(stack_clean)))
        stack_scaled = stack_clean * (PEAK_NORMALISATION / peak)
        q_true = q_true_from_meta(meta)

        ref_img = cora_reconstruct(stack_scaled, meta, q_true)
        ref_png = os.path.join(img_dir, f"{seed}_noisefree_REF.png")
        ref_npz = os.path.join(npz_dir, f"{seed}_noisefree_REF.npz")
        _save_png(ref_img, ref_png)
        np.savez_compressed(ref_npz, img=ref_img.astype(np.float32),
                            q=q_true, seed=seed, dBW=-np.inf, method="ref_qtrue")
        print(f"[seed={seed}] CORA noise-free ref -> {ref_png}", flush=True)

        wf = np.mean(stack_scaled.reshape(9, meta["H"], meta["W"]), axis=0)
        wf_up = np.kron(wf, np.ones((2, 2)))
        wf_up = 255.0 * wf_up / max(wf_up.max(), 1e-9)
        _save_png(wf_up, os.path.join(img_dir, f"{seed}_widefield.png"))
        np.savez_compressed(
            os.path.join(npz_dir, f"{seed}_widefield.npz"),
            img=wf_up.astype(np.float32),
            q=np.full((3, 2), np.nan), seed=seed, dBW=-np.inf, method="widefield",
        )

        for dBW in dBWs:
            rng = np.random.default_rng(int(seed) * 1000 + int(dBW))
            noise = wgn(stack_scaled.shape, dBW, rng)
            stack_noisy = stack_scaled + noise
            recs_for_cell = [r for r in src_recs
                             if r["seed"] == seed and int(r["dBW"]) == dBW]
            for src_rec in recs_for_cell:
                m = src_rec["method"]
                tag = f"{seed}_{int(dBW)}_{m}"
                png_path = os.path.join(img_dir, tag + ".png")
                npz_path = os.path.join(npz_dir, tag + ".npz")
                t0 = time.time()
                if src_rec.get("status") == "ok":
                    q_est = np.asarray(src_rec["q_est"], dtype=np.float64)
                    try:
                        img = cora_reconstruct(stack_noisy, meta, q_est)
                        status = "ok"
                        err_msg = None
                        _save_png(img, png_path)
                        np.savez_compressed(
                            npz_path, img=img.astype(np.float32),
                            q=q_est, seed=seed, dBW=dBW, method=m,
                            q_err_mean_pix=src_rec.get("q_err_mean_pix"),
                        )
                    except Exception as e:
                        status = "error"
                        err_msg = str(e)
                else:
                    status = src_rec.get("status", "skip")
                    err_msg = src_rec.get("error")
                dt = time.time() - t0
                rec = {
                    "seed": int(seed),
                    "dBW": float(dBW),
                    "method": m,
                    "png": os.path.relpath(png_path, _ROOT).replace("\\", "/"),
                    "npz": os.path.relpath(npz_path, _ROOT).replace("\\", "/"),
                    "q_est": src_rec["q_est"],
                    "q_err_mean_pix": src_rec.get("q_err_mean_pix"),
                    "elapsed_s": float(dt),
                    "status": status,
                }
                if err_msg:
                    rec["error"] = err_msg
                new_recs.append(rec)
                print(f"  seed={seed}  dBW={dBW:4d}  {m:11s} "
                      f"({dt:.2f}s)", flush=True)

    elapsed = time.time() - t_start
    out = {
        "config": {
            **BASE_PARAMS,
            "peak_normalisation": PEAK_NORMALISATION,
            "seeds": seeds,
            "dBW": dBWs,
            "methods": methods,
            "elapsed_s": elapsed,
            "n_records": len(new_recs),
            "reconstructor": "cora",
            "source_records": os.path.relpath(src_records, _ROOT).replace("\\", "/"),
        },
        "records": new_recs,
    }
    json_path = os.path.join(out_dir, "records.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {json_path}  elapsed={elapsed:.1f}s  n={len(new_recs)}")


if __name__ == "__main__":
    main()
