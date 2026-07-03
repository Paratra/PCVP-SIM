"""Monte-Carlo benchmark runner for SIM parameter-estimation methods."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vpsim import SimParams, simulate_stack, estimate_q_vp
from vpsim.recon import demodulate_3dirs_3phases
from vpsim.fft_utils import build_pupil, otf_from_pupil
from baselines import AVAILABLE_BASELINES, run_baseline
from theory import compute_crb_for_sim


def q_true_from_meta(meta: Dict[str, Any]) -> np.ndarray:
    H = int(meta["H"]); W = int(meta["W"]); dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k*np.sin(th)*H*dx, k*np.cos(th)*W*dx], axis=-1)


def _run_vp_sim(stack: np.ndarray, meta: Dict[str, Any], **kw) -> np.ndarray:
    H = int(meta["H"]); W = int(meta["W"])
    P, _, _, _ = build_pupil(H, W, float(meta["dx"]),
                              float(meta["NA_det"]), float(meta["lambda_em"]),
                              dict(meta.get("zernike_coeffs", {}) or {}))
    OTF, _ = otf_from_pupil(P)
    stack3 = stack.reshape(3, 3, H, W).astype(np.float64)
    bands, _ = demodulate_3dirs_3phases(stack3, assume_in_spatial=True)
    q, _ = estimate_q_vp(bands, OTF, **kw)
    return q


def _run_single(method: str, stack: np.ndarray, meta: Dict[str, Any],
                vp_kw: Optional[Dict[str, Any]] = None) -> np.ndarray:
    if method == "vp":
        return _run_vp_sim(stack, meta, **(vp_kw or {}))
    return run_baseline(method, stack, meta)


@dataclass
class ExpResult:
    method: str
    Iph: float
    contrast: float
    seed: int
    q_true: np.ndarray
    q_est: np.ndarray
    err_per_dir_pix: np.ndarray
    err_mean_pix: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method, "Iph": self.Iph, "contrast": self.contrast,
            "seed": self.seed,
            "q_true": self.q_true.tolist(),
            "q_est": self.q_est.tolist(),
            "err_per_dir_pix": self.err_per_dir_pix.tolist(),
            "err_mean_pix": float(self.err_mean_pix),
        }


def run_experiment(method: str, params: SimParams,
                   seed: int = 0, vp_kw: Optional[Dict[str, Any]] = None) -> ExpResult:
    p = SimParams(**{**params.__dict__, "obj_seed": int(seed)})
    stack, meta, *_ = simulate_stack(p)
    q_true = q_true_from_meta(meta)
    try:
        q_est = _run_single(method, stack, meta, vp_kw=vp_kw)
    except Exception:
        q_est = np.full((3, 2), np.nan)
    err = np.linalg.norm(q_est - q_true, axis=-1)
    return ExpResult(method=method, Iph=p.Iph, contrast=p.contrast, seed=int(seed),
                      q_true=q_true, q_est=q_est, err_per_dir_pix=err,
                      err_mean_pix=float(np.nanmean(err)))


def run_sweep(methods: Sequence[str],
              base_params: SimParams,
              Iph_list: Sequence[float],
              contrast_list: Sequence[float] = (0.9,),
              seeds: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7),
              include_crb: bool = True,
              verbose: bool = True) -> Dict[str, Any]:
    """Run a full Monte-Carlo sweep over Iph, contrast, seeds, methods.

    Returns a dict with keys:
    - 'records': list of ExpResult.to_dict()
    - 'crb': dict mapping (Iph, contrast) -> CRB dict from theory.compute_crb_for_sim
    - 'rmse_table': dict (method, Iph, contrast) -> RMSE across seeds, per direction
    """
    records: List[Dict[str, Any]] = []
    rmse_tab: Dict[Tuple[str, float, float], Dict[str, float]] = {}
    crb_tab: Dict[Tuple[float, float], Dict[str, Any]] = {}
    for Iph in Iph_list:
        for c in contrast_list:
            per_method_errs: Dict[str, List[np.ndarray]] = {m: [] for m in methods}
            # Reference object + meta for CRB
            p_ref = SimParams(**{**base_params.__dict__, "Iph": float(Iph),
                                  "contrast": float(c), "obj_seed": int(seeds[0])})
            _, meta_ref, _, _, _, _, _, obj_ref = simulate_stack(p_ref)
            if include_crb:
                crb = compute_crb_for_sim(obj_ref, meta_ref, Iph=float(Iph),
                                          background=float(p_ref.background))
                crb_tab[(float(Iph), float(c))] = {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in crb.items()
                }

            for s in seeds:
                p = SimParams(**{**base_params.__dict__, "Iph": float(Iph),
                                  "contrast": float(c), "obj_seed": int(s)})
                stack, meta, *_ = simulate_stack(p)
                qT = q_true_from_meta(meta)
                for m in methods:
                    try:
                        qE = _run_single(m, stack, meta)
                    except Exception:
                        qE = np.full_like(qT, np.nan)
                    err = np.linalg.norm(qE - qT, axis=-1)
                    per_method_errs[m].append(err)
                    rec = ExpResult(method=m, Iph=float(Iph), contrast=float(c),
                                     seed=int(s), q_true=qT, q_est=qE,
                                     err_per_dir_pix=err,
                                     err_mean_pix=float(np.nanmean(err)))
                    records.append(rec.to_dict())
                if verbose:
                    print(f"[sweep] Iph={Iph:.0f} c={c:.2f} seed={s} done "
                          + "  ".join([f"{m}={np.nanmean(per_method_errs[m][-1]):.4f}" for m in methods]))
            for m in methods:
                arr = np.asarray(per_method_errs[m], dtype=np.float64)  # (seeds, dirs)
                rmse_per_dir = np.sqrt(np.nanmean(arr**2, axis=0))
                rmse_tab[(m, float(Iph), float(c))] = {
                    "rmse_per_dir": rmse_per_dir.tolist(),
                    "rmse_overall": float(np.sqrt(np.nanmean(arr**2))),
                    "mean_per_dir": np.nanmean(arr, axis=0).tolist(),
                    "std_per_dir": np.nanstd(arr, axis=0).tolist(),
                    "n_seeds": int(arr.shape[0]),
                }
    return {
        "records": records,
        "rmse_table": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in rmse_tab.items()},
        "crb_table": {f"{k[0]}|{k[1]}": v for k, v in crb_tab.items()},
    }
