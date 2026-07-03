"""Unified front-door for SIM parameter-estimation methods in this standalone
package.

Usage
-----
    import numpy as np
    from methods import run_method, AVAILABLE_METHODS

    # stack: (N, H, W) with N = n_angles * n_phases, any dtype
    # meta:  dict with SI-unit keys H, W, dx, NA_det, lambda_em
    q = run_method("pca", stack, meta)         # -> (n_angles, 2) dy/dx pixels
    q = run_method("flexsim", stack, meta)
    q = run_method("fairsim", stack, meta)
    q = run_method("pop", stack, meta)         # integer-pixel q + SIM phase

Currently seven estimator keys are active in this standalone:

    Sub-pixel ``q`` estimators:
        "pca"       — PCA-SIM
        "cor"       — cross-correlation / FairSIM-style (PCASIM port)
        "flexsim"   — FlexSIM (faithful port of the official MATLAB)
        "fairsim"   — fairSIM (faithful port of the official Java)

    Integer-pixel / phase estimators (use for phase-accuracy benchmarks):
        "pop"       — peak-of-product
        "acr"       — auto-correlation
        "irt"       — image-recombination transform

Disabled (implementation preserved; commented out of the registry — see
``baselines/api.py`` and the ``DISABLED`` markers in this file):

    "vp"                                — VP-SIM native variable-projection
    "pop+refine", "acr+refine",
    "irt+refine"                        — POP/ACR/IRT with Nelder-Mead subpixel pass
    "dcor"                              — golden-section bisection on COR

The parent project additionally hosts **PCVP** (renamed from
``vp_ev_free`` / "EVP-SIM Phase A"), VP-Robust, and the rest of the EVP-SIM
family.  Those depend on ``vpsim/vp_estimator_ev.py`` /
``baselines/vp_robust.py`` which are not bundled in this standalone.

See ``METHODS.md`` for per-method algorithmic detail and paper citations.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from baselines import run_baseline, AVAILABLE_BASELINES


# ============================================================================
# Per project decision, only PCA-SIM / COR / FlexSIM / fairSIM are exposed as
# active methods.  The native VP-SIM estimator ("vp"), as well as POP / ACR /
# IRT / dCOR (listed inside AVAILABLE_BASELINES historically), are kept in
# the codebase but disabled at the dispatcher level.  To re-enable VP-SIM,
# uncomment the ``("vp",) +`` prefix below and uncomment the ``if key == "vp"``
# branch in :func:`run_method`.
# ============================================================================
AVAILABLE_METHODS: Tuple[str, ...] = AVAILABLE_BASELINES  # ("vp",) + AVAILABLE_BASELINES


def _run_vp_native(stack: np.ndarray, meta: Dict[str, Any], **vp_kwargs) -> np.ndarray:
    """VP-SIM plain (no A1 multi-peak, no A2 120-deg joint fit).

    Wraps ``vpsim.estimate_q_vp`` with the standard demod + OTF build pipeline.
    """
    from vpsim import estimate_q_vp
    from vpsim.recon import demodulate_3dirs_3phases
    from vpsim.fft_utils import build_pupil, otf_from_pupil

    H = int(meta["H"])
    W = int(meta["W"])
    dx = float(meta["dx"])
    na = float(meta["NA_det"])
    lam_em = float(meta["lambda_em"])
    zernike = dict(meta.get("zernike_coeffs", {}) or {})

    P, _, _, _ = build_pupil(H, W, dx, na, lam_em, zernike)
    OTF, _ = otf_from_pupil(P)

    n_a = int(meta.get("n_angles", 3))
    n_p = int(meta.get("n_phases", 3))
    stack_f64 = np.asarray(stack, dtype=np.float64).reshape(n_a, n_p, H, W)
    bands, _ = demodulate_3dirs_3phases(stack_f64, assume_in_spatial=True)
    q, _ = estimate_q_vp(bands, OTF, **vp_kwargs)
    return q


def run_method(name: str,
               stack: np.ndarray,
               meta: Dict[str, Any],
               **kwargs: Any) -> np.ndarray:
    """Dispatch by method name.  Only PCA-SIM / COR / FlexSIM / fairSIM are
    currently enabled; ``run_baseline`` will raise ``ValueError`` for any
    other key (including ``vp``).
    """
    key = str(name).strip().lower()
    # ---- DISABLED: native VP-SIM dispatch (see AVAILABLE_METHODS header) ----
    # if key == "vp":
    #     return _run_vp_native(stack, meta, **kwargs)
    return run_baseline(key, stack, meta, **kwargs)


def run_all_methods(stack: np.ndarray,
                    meta: Dict[str, Any],
                    methods=None,
                    **kwargs: Any) -> Dict[str, np.ndarray]:
    """Run every requested method (or all of them) and collect results.

    Any method that raises is recorded as ``NaN`` with the exception text
    stored under ``f"{name}__error"`` for post-mortem.
    """
    keys = tuple(methods) if methods is not None else AVAILABLE_METHODS
    out: Dict[str, np.ndarray] = {}
    for k in keys:
        try:
            out[k] = run_method(k, stack, meta, **kwargs)
        except Exception as e:
            n_a = int(meta.get("n_angles", 3))
            out[k] = np.full((n_a, 2), np.nan)
            out[f"{k}__error"] = str(e)
    return out


__all__ = ["run_method", "run_all_methods", "AVAILABLE_METHODS"]
