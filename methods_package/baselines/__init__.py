"""Baseline SIM parameter estimation methods.

Each method follows a common signature::

    q_dy_dx = method(stack, meta, **kwargs)

where

* ``stack`` is the (N, H, W) raw SIM image stack (N = n_angles * n_phases),
* ``meta`` is a dict with keys
  ``H, W, dx, NA_det, lambda_em`` (SI units: metres) and optionally
  ``n_angles``, ``n_phases``, ``thetas_rad``,
* ``q_dy_dx`` is a (n_angles, 2) array of estimated wave-vectors in
  cycles-per-domain (pixel offsets from DC).

Active baselines (this standalone package)
------------------------------------------

Sub-pixel wave-vector estimators — use these for ``q`` accuracy benchmarks:

* **PCA-SIM**  (``pca``; Qian et al., eLight 2023)            — principal-component ratio.
* **COR**      (``cor``; Wicker, Opt. Express 2013; FairSIM)  — cross-correlation of shifted bands.
* **FlexSIM**  (``flexsim``; Soubies et al., J. Microscopy 2024) — grid + gradient-descent,
  ported line-by-line from the official FlexSIM MATLAB code.
* **fairSIM**  (``fairsim``; Muller et al., Nat. Commun. 2016)    — spatial-correlation-map
  coarse peak + iterative sub-pixel fit; ported line-by-line from the official
  fairSIM Java code.

Integer-pixel / phase estimators — use these for SIM phase accuracy
comparisons; their ``q`` output is integer-pixel only:

* **POP**      (``pop``; Shroff et al., Opt. Lett. 2009)      — peak-of-product.
* **ACR**      (``acr``; Wicker, Opt. Express 2013)           — auto-correlation.
* **IRT**      (``irt``; Zhou et al., Opt. Express 2016)      — image-recombination transform.

Implemented but disabled at the registry level
----------------------------------------------
The following entries are commented out of ``AVAILABLE_BASELINES`` and
``_REGISTRY`` in :mod:`baselines.api`. The implementation source is preserved
verbatim; re-enable by uncommenting both lines.

* **POP+refine**, **ACR+refine**, **IRT+refine** — POP/ACR/IRT with a
  Nelder-Mead subpixel pass.
* **dCOR**     (``dcor``; Qian et al., Opt. Lasers Eng. 2024) — golden-section bisection
  refinement on the COR coarse peak.

The parent project additionally hosts **PCVP** (renamed ``vp_ev_free`` /
EVP-SIM Phase A) and the rest of the EVP-SIM and VP-Robust families. Those
depend on ``vpsim/vp_estimator_ev.py`` and ``baselines/vp_robust.py``, which
are not bundled in this standalone.

See :mod:`baselines.matlab_ports` for the low-level PCA/COR/POP/ACR/IRT
implementations ported from the MATLAB reference code of Qian et al.'s
PCA-SIM package.  See the fidelity reports in ``docs/fidelity/`` (in the
parent project tree, not shipped in this standalone package) for MATLAB
vs. Python side-by-side.
"""

from __future__ import annotations

from .api import (
    run_baseline,
    run_all_baselines,
    AVAILABLE_BASELINES,
)

__all__ = [
    "run_baseline",
    "run_all_baselines",
    "AVAILABLE_BASELINES",
]
