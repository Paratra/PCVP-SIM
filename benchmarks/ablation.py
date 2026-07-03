"""Ablation harness for VP-SIM: switch features on/off and measure accuracy."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from vpsim import SimParams, simulate_stack, estimate_q_vp
from vpsim.recon import demodulate_3dirs_3phases
from vpsim.fft_utils import build_pupil, otf_from_pupil

from .runner import q_true_from_meta


# Feature flags -> kwargs overriding estimate_q_vp_single_dir's defaults.
# "full" is the default recommended configuration (everything on).
ABLATION_CONFIGS: Dict[str, Dict[str, Any]] = {
    "full":              {},  # defaults
    "no_wiener":         {"wiener_rel": 1e6},   # huge regularizer -> flat U,V+,V-, loses weighting
    "no_stage2":         {"two_stage": False, "beta_high": 0.0},
    "beta0":             {"beta_high": 0.0},
    "no_subpixel":       {"subpixel_refine": False},
    "no_smoothing":      {"smooth_iters": 0},
    "harsh_otf_thresh":  {"otf_amp_thresh": 0.30},
    "soft_otf_thresh":   {"otf_amp_thresh": 0.01},
}


def run_ablation(base_params: SimParams,
                 Iph_list: Sequence[float] = (500.0, 2000.0, 10000.0),
                 seeds: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7),
                 configs: Dict[str, Dict[str, Any]] = ABLATION_CONFIGS,
                 verbose: bool = True) -> Dict[str, Any]:
    """For each config and each Iph, run seeds and report RMSE across seeds.

    Returns dict with per-config {Iph -> stats}.
    """
    results: Dict[str, Dict[float, Dict[str, Any]]] = {c: {} for c in configs}
    for Iph in Iph_list:
        per_cfg_errs: Dict[str, List[np.ndarray]] = {c: [] for c in configs}
        for s in seeds:
            p = SimParams(**{**base_params.__dict__, "Iph": float(Iph),
                              "obj_seed": int(s)})
            stack, meta, *_ = simulate_stack(p)
            qT = q_true_from_meta(meta)
            H = int(meta["H"]); W = int(meta["W"])
            P, _, _, _ = build_pupil(H, W, float(meta["dx"]),
                                      float(meta["NA_det"]), float(meta["lambda_em"]),
                                      dict(meta.get("zernike_coeffs", {}) or {}))
            OTF, _ = otf_from_pupil(P)
            stack3 = stack.reshape(3, 3, H, W).astype(np.float64)
            bands, _ = demodulate_3dirs_3phases(stack3, assume_in_spatial=True)
            for cfg_name, kw in configs.items():
                try:
                    qE, _ = estimate_q_vp(bands, OTF, **kw)
                except Exception:
                    qE = np.full_like(qT, np.nan)
                err = np.linalg.norm(qE - qT, axis=-1)
                per_cfg_errs[cfg_name].append(err)
            if verbose:
                tag = " ".join([f"{c}={np.nanmean(per_cfg_errs[c][-1]):.4f}" for c in configs])
                print(f"[abl] Iph={Iph:.0f} seed={s}  {tag}")
        for cfg_name in configs:
            arr = np.asarray(per_cfg_errs[cfg_name], dtype=np.float64)
            results[cfg_name][float(Iph)] = {
                "rmse_overall": float(np.sqrt(np.nanmean(arr**2))),
                "mean_per_dir": np.nanmean(arr, axis=0).tolist(),
                "std_per_dir": np.nanstd(arr, axis=0).tolist(),
                "n_seeds": int(arr.shape[0]),
            }
    return results
