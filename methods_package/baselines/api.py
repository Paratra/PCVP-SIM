"""Unified baseline API for SIM parameter estimation.

Call ``run_baseline(method, stack, meta)`` or iterate via
``run_all_baselines``.  Valid method keys are in ``AVAILABLE_BASELINES``.
"""
from __future__ import annotations
from typing import Any, Callable, Dict, Tuple
import numpy as np

from .matlab_ports import (
    build_matlab_param, run_parameter_estimators,
    estimates_to_q_dy_dx, DirectionEstimate,
)
from .subpixel_refine import refine_peaks_subpixel
from .flexsim import estimate_flexsim
from .dcor_sim import estimate_dcor
from .fairsim_port import estimate_fairsim


# ============================================================================
# Active baselines (standalone methods_package).  Seven methods are kept
# enabled:
#
#   Sub-pixel wave-vector estimators: PCA-SIM, COR, FlexSIM, fairSIM.
#   Integer-pixel / phase estimators (for phase-accuracy comparisons):
#     POP, ACR, IRT.
#
# Note: PCVP (the renamed EVP-SIM Phase-A variant) lives in the parent
# project and is NOT bundled in this standalone — see ``methods_package/
# README.md``.
#
# ``pop+refine`` / ``acr+refine`` / ``irt+refine`` (Nelder-Mead subpixel)
# and ``dcor`` (golden-section bisection refinement) remain implemented
# below but are intentionally disabled.  To re-enable a method, uncomment
# both its tuple entry here and its line in ``_REGISTRY``.
# ============================================================================
AVAILABLE_BASELINES: Tuple[str, ...] = (
    "pca", "cor", "flexsim", "fairsim",
    "pop", "acr", "irt",
    # ---- DISABLED ----
    # "pop+refine", "acr+refine", "irt+refine",
    # "dcor",
)


def _build_param(meta, nr_dirs=3, nr_phases=3):
    return build_matlab_param(
        img_size=int(meta["H"]),
        microns_per_pixel=float(meta["dx"]) * 1e6,
        na=float(meta["NA_det"]),
        lambda_um=float(meta["lambda_em"]) * 1e6,
        nr_dirs=nr_dirs, nr_phases=nr_phases,
    )


def _matlab_method(method, stack, meta, refine=False, **kw):
    param = _build_param(meta)
    out = run_parameter_estimators(
        np.asarray(stack, dtype=np.float64), param,
        methods=[method],
        filter_size=int(kw.get("filter_size", 11)),
        mask_size=int(kw.get("mask_size", 3)),
    )
    q = estimates_to_q_dy_dx(out[method])
    if refine and method in ("pop", "acr", "irt"):
        q = refine_peaks_subpixel(stack, meta, q_integer=q)
    return q


def _baseline_pca(stack, meta, **kw): return _matlab_method("pca", stack, meta, **kw)
def _baseline_cor(stack, meta, **kw): return _matlab_method("cor", stack, meta, **kw)
def _baseline_pop(stack, meta, **kw): return _matlab_method("pop", stack, meta, refine=False, **kw)
def _baseline_acr(stack, meta, **kw): return _matlab_method("acr", stack, meta, refine=False, **kw)
def _baseline_irt(stack, meta, **kw): return _matlab_method("irt", stack, meta, refine=False, **kw)
def _baseline_pop_refine(stack, meta, **kw): return _matlab_method("pop", stack, meta, refine=True, **kw)
def _baseline_acr_refine(stack, meta, **kw): return _matlab_method("acr", stack, meta, refine=True, **kw)
def _baseline_irt_refine(stack, meta, **kw): return _matlab_method("irt", stack, meta, refine=True, **kw)
def _baseline_dcor(stack, meta, **kw): return estimate_dcor(stack, meta, **kw)
def _baseline_flexsim(stack, meta, **kw): return estimate_flexsim(stack, meta, **kw)
def _baseline_fairsim(stack, meta, **kw): return estimate_fairsim(stack, meta, **kw)


_REGISTRY: Dict[str, Callable[..., np.ndarray]] = {
    # --- Sub-pixel wave-vector estimators ---
    "pca": _baseline_pca,
    "cor": _baseline_cor,
    "flexsim": _baseline_flexsim,
    "fairsim": _baseline_fairsim,
    # --- Integer-pixel / phase estimators ---
    # POP / ACR / IRT return integer-pixel ``q`` peaks; their value is the
    # SIM-phase estimate they emit alongside.  Used for phase-accuracy
    # benchmarking, NOT for sub-pixel ``q`` comparison.
    "pop": _baseline_pop,
    "acr": _baseline_acr,
    "irt": _baseline_irt,
    # ---- DISABLED entries ----
    # "pop+refine": _baseline_pop_refine,
    # "acr+refine": _baseline_acr_refine,
    # "irt+refine": _baseline_irt_refine,
    # "dcor": _baseline_dcor,
}


def run_baseline(method, stack, meta, **kwargs):
    key = method.strip().lower()
    if key not in _REGISTRY:
        raise ValueError(
            "Unknown baseline " + repr(method) + ". Options: " + str(sorted(_REGISTRY.keys()))
        )
    return _REGISTRY[key](stack, meta, **kwargs)


def run_all_baselines(stack, meta, methods=None, **kwargs):
    keys = tuple(methods) if methods is not None else AVAILABLE_BASELINES
    out = {}
    for k in keys:
        try:
            out[k] = run_baseline(k, stack, meta, **kwargs)
        except Exception as e:
            out[k] = np.full((int(meta.get("n_angles", 3)), 2), np.nan)
            out[f"{k}__error"] = str(e)
    return out
