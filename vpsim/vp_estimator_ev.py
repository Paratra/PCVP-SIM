from __future__ import annotations

"""EVP-SIM: Evidence-regularized Variable Projection SIM.

This module implements the Phase A-E upgrade of VP-SIM described in
``docs/vp_sim_modification_plan.md``. It is a **new** estimator that lives
alongside the legacy ``vp_estimator.py``.

The new estimator provides three ``objective`` modes that correspond to the
Phase A/B/D upgrades:

* ``free_coherence``   — robust patches on the legacy coherence objective
                         (Phase A only).
* ``phys_coherence``   — hard conjugate-sideband coherence
                         (Phase A + Phase B).
* ``phys_evidence``    — Bayesian evidence over the ``a``/``b`` nuisances
                         via a Woodbury 2x2 inverse
                         (Phase A + B + D).

Common to all modes:

* legal-q masks with overlap-fraction and annular (hard) constraint,
* robust median/MAD z-score over the legal region,
* top-K local-maxima candidate extraction with non-maximum suppression,
* scale-space fusion over a ``gamma_schedule``,
* subpixel refinement with Hessian negative-definite check,
* optional soft annular prior contribution to ranking.

The numerics reuse building blocks from ``vp_estimator.py`` to keep
behaviour identical where it matters (FFT conventions, ``_corr2c``/``_negq_map``
shift-map algebra, phase-ramp subpixel shifts, etc.).
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .fft_utils import fft2c, ifft2c
from .recon import fourier_shift_spectrum
from .vp_estimator import (
    _blur3x3_wrap,
    _cached_shift_basis,
    _circle_mask,
    _corr2c,
    _eval_objective_for_q,
    _inner_frac_from_otf_ratio,
    _mask_radius_px,
    _negq_map,
    _weights_v3,
    estimate_q_initial_peak,
)


BandKey = Tuple[int, int]  # (theta, sigma)


# ============================================================================
# Dataclass (EVP-SIM QC payload)
# ============================================================================


@dataclass
class VPEvQCEstimate:
    """QC/diagnostic payload for one direction of EVP-SIM.

    Mirrors ``VPQCEstimate`` from the legacy estimator and adds the
    evidence-specific fields required by Phase A-E.
    """

    # q and sideband scalars
    q_dy: float = 0.0
    q_dx: float = 0.0
    alpha_plus: complex = 0.0 + 0.0j
    alpha_minus: complex = 0.0 + 0.0j

    # Search diagnostics
    score: float = 0.0
    vp_sse: float = 0.0
    rho_plus: float = 0.0
    rho_minus: float = 0.0
    n_plus: int = 0
    n_minus: int = 0
    peak_score: float = 0.0
    second_score: float = 0.0
    search_radius_used: float = 0.0

    # Evidence-specific fields
    objective: str = "phys_evidence"
    confidence: float = 0.0
    posterior_entropy: float = 0.0
    z_peak: float = 0.0
    z_gap: float = 0.0  # top1 - top2 in z-units
    q_radius: float = 0.0
    q_prior_penalty: float = 0.0
    used_global: bool = False
    n_candidates: int = 0
    hessian_negdef: bool = True
    alpha_mismatch_ratio: float = 0.0  # |b| / |a|
    a_physical: complex = 0.0 + 0.0j
    b_mismatch: complex = 0.0 + 0.0j

    # Bookkeeping
    refined: bool = False
    version: str = "ev1"
    debug: Optional[Dict[str, Any]] = None

    @property
    def modulation_depth(self) -> float:
        return float(abs(self.alpha_plus) + abs(self.alpha_minus))


# ============================================================================
# Phase A: legal masks, robust z-score, top-K NMS
# ============================================================================


def _legal_q_mask(
    shape: Tuple[int, int],
    n_map: np.ndarray,
    n_neg: np.ndarray,
    min_overlap: float,
    q_min: Optional[float] = None,
    q_max: Optional[float] = None,
) -> np.ndarray:
    """Return a boolean (H, W) mask of q-shifts that are allowed.

    A shift (dy, dx) is legal if

      1. both forward-overlap ``n_map`` and reverse-overlap ``n_neg`` are at
         least ``min_overlap``, and
      2. ``q_min <= sqrt(dy**2 + dx**2) <= q_max`` (if provided).

    Coordinates use the centered-FFT convention: the DC pixel is at
    ``(cy, cx) = (H // 2, W // 2)``.
    """
    H, W = int(shape[0]), int(shape[1])
    cy, cx = H // 2, W // 2

    yy, xx = np.indices((H, W))
    dy = yy.astype(np.float64) - float(cy)
    dx = xx.astype(np.float64) - float(cx)
    q_rad = np.sqrt(dy * dy + dx * dx)

    legal = (np.asarray(n_map, dtype=np.float64) >= float(min_overlap)) & (
        np.asarray(n_neg, dtype=np.float64) >= float(min_overlap)
    )

    if q_min is not None:
        legal &= q_rad >= float(q_min)
    if q_max is not None:
        legal &= q_rad <= float(q_max)

    # Always keep within a sane physical cutoff
    r_phys_max = 0.49 * float(min(H, W))
    legal &= q_rad <= r_phys_max
    return legal


def _robust_zscore_map(
    score: np.ndarray,
    legal_mask: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, float, float]:
    """Median/MAD-based robust z-score computed over ``legal_mask``.

    Returns ``(zscore_map, median, mad)`` where illegal pixels are set to
    ``-inf`` so they never win a max.
    """
    s = np.asarray(score, dtype=np.float64)
    finite_mask = np.isfinite(s)
    mask = np.asarray(legal_mask, dtype=bool) & finite_mask
    vals = s[mask]
    if vals.size == 0:
        zmap = np.full_like(s, -np.inf)
        return zmap, 0.0, float(eps)

    med = float(np.median(vals))
    mad = float(1.4826 * np.median(np.abs(vals - med))) + float(eps)
    zmap = (s - med) / mad
    # Put illegal / non-finite to -inf so they cannot be picked
    zmap = np.where(mask, zmap, -np.inf)
    return zmap, med, mad


def _topk_local_maxima(
    score_z: np.ndarray,
    legal_mask: np.ndarray,
    k: int = 20,
    exclusion_radius: int = 5,
) -> List[Dict[str, float]]:
    """Greedy non-maximum suppression over ``legal_mask``.

    Returns up to ``k`` candidates as dicts with keys
    ``dy, dx, z`` (sorted by ``z`` descending). Coordinates are **centered**
    (i.e. ``dy = y - cy``). The input map is modified only in a local copy.
    """
    z = np.asarray(score_z, dtype=np.float64).copy()
    mask = np.asarray(legal_mask, dtype=bool)
    z = np.where(mask & np.isfinite(z), z, -np.inf)

    H, W = z.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.indices((H, W))

    out: List[Dict[str, float]] = []
    r2 = float(max(1, int(exclusion_radius))) ** 2

    for _ in range(int(max(1, k))):
        flat = int(np.argmax(z))
        yb, xb = np.unravel_index(flat, (H, W))
        val = float(z[yb, xb])
        if not np.isfinite(val):
            break
        out.append(
            {
                "dy": float(yb - cy),
                "dx": float(xb - cx),
                "z": float(val),
            }
        )
        # Zero-out a disk around the peak to enforce NMS.
        disc = (yy - int(yb)) ** 2 + (xx - int(xb)) ** 2 <= r2
        z = np.where(disc, -np.inf, z)

    return out


# ============================================================================
# Phase B: compound correlation maps and {free,phys}-coherence scores
# ============================================================================


def _fast_maps_components_v3(
    U: np.ndarray,
    V: np.ndarray,
    base_mask: np.ndarray,
    mask_v: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compound correlation maps for one sideband.

    Mirrors ``_fast_maps_v3`` from the legacy estimator but returns the raw
    components without collapsing them into ``rho``. This lets callers build
    both the free-coherence score and the physical-coherence score without
    recomputing the inner products.

    Outputs (all of shape (H, W)):
        uv_map : complex correlation ``conj(w*Mu*U) * V`` mapped to q
        uu_map : real correlation   ``(w*Mu*|U|^2) * Mv``
        vv_map : real correlation   ``(w*Mu) * |V|^2``
        n_map  : real correlation   ``Mu * Mv`` (overlap pixel count)
    """
    Uc = np.asarray(U, dtype=np.complex128)
    Vc = np.asarray(V, dtype=np.complex128)
    w = np.asarray(weights, dtype=np.float64)

    Mu = np.asarray(base_mask, dtype=np.float64)
    Mv = np.asarray(mask_v, dtype=np.float64)

    A = (w * Mu) * Uc  # _corr2c uses conj(A), which gives conj(w*Mu*U) * V
    Duu = (w * Mu) * (np.abs(Uc) ** 2)
    Bw = (w * Mu)

    uv_map = _corr2c(A, Vc)
    uu_map = np.real(_corr2c(Duu, Mv))
    vv_map = np.real(_corr2c(Bw, (np.abs(Vc) ** 2)))
    n_map = np.real(_corr2c(Mu, Mv))

    # Numerical hygiene
    uu_map = np.where(np.isfinite(uu_map), np.maximum(uu_map, 0.0), 0.0)
    vv_map = np.where(np.isfinite(vv_map), np.maximum(vv_map, 0.0), 0.0)
    n_map = np.where(np.isfinite(n_map), np.maximum(n_map, 0.0), 0.0)
    return uv_map, uu_map, vv_map, n_map


def _score_free(
    uv_p: np.ndarray,
    uu_p: np.ndarray,
    vv_p: np.ndarray,
    uv_m_neg: np.ndarray,
    uu_m_neg: np.ndarray,
    vv_m_neg: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Legacy-equivalent free-coherence score: ``rho_+^2 + rho_{-,neg}^2``.

    All inputs are already in the ``+q`` coordinate system (the ``-`` side
    has been pre-mapped with ``_negq_map``). This matches the legacy score
    definition when ``objective='free_coherence'``.
    """
    den_p = np.sqrt((uu_p + eps) * (vv_p + eps))
    den_m = np.sqrt((uu_m_neg + eps) * (vv_m_neg + eps))
    rho_p = np.where(den_p > 0, np.abs(uv_p) / den_p, 0.0)
    rho_m = np.where(den_m > 0, np.abs(uv_m_neg) / den_m, 0.0)
    rho_p = np.where(np.isfinite(rho_p), rho_p, 0.0)
    rho_m = np.where(np.isfinite(rho_m), rho_m, 0.0)
    return (rho_p ** 2) + (rho_m ** 2)


def _score_phys(
    uv_p: np.ndarray,
    uu_p: np.ndarray,
    vv_p: np.ndarray,
    uv_m_neg: np.ndarray,
    uu_m_neg: np.ndarray,
    vv_m_neg: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Physical conjugate-sideband coherence score.

    ``S_phys(q) = |c_+ + conj(c_-)|^2 / ((uu_+ + uu_{-,neg}) (vv_+ + vv_{-,neg}) + eps)``

    where ``c_+ = uv_p`` and ``c_- = uv_{m,neg}`` are the complex
    correlations of the shifted ``+/-`` sidebands against the baseband ``U``.
    """
    num = uv_p + np.conj(uv_m_neg)
    den = (uu_p + uu_m_neg) * (vv_p + vv_m_neg) + eps
    out = (np.abs(num) ** 2) / den
    return np.where(np.isfinite(out), out, 0.0)


# ============================================================================
# Phase D: Bayesian evidence (Woodbury 2x2) at a given q
# ============================================================================


def _shift_spectrum(
    V: np.ndarray,
    q_dy: float,
    q_dx: float,
    V_spatial: Optional[np.ndarray] = None,
    shift_basis: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Phase-ramp shift of a centered-FFT spectrum, with optional fast path."""
    if V_spatial is not None and shift_basis is not None:
        yy_over_h, xx_over_w = shift_basis
        phase = np.exp(
            -1j * 2.0 * np.pi * (float(q_dy) * yy_over_h + float(q_dx) * xx_over_w)
        )
        return fft2c(V_spatial * phase)
    return fourier_shift_spectrum(V, (q_dy, q_dx))


def _eval_evidence_phys_for_q(
    U: np.ndarray,
    Vp: np.ndarray,
    Vm: np.ndarray,
    base_mask: np.ndarray,
    weights: np.ndarray,
    q_dy: float,
    q_dx: float,
    tau_a2: float = 0.05,
    tau_b2: float = 0.005,
    sigma2: Optional[float] = None,
    Vp_spatial: Optional[np.ndarray] = None,
    Vm_spatial: Optional[np.ndarray] = None,
    shift_basis: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    u_nonzero_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Bayesian evidence log p(y|q) for the physical conjugate-sideband model.

    See ``docs/vp_sim_modification_plan.md`` section 5 for the derivation.
    This implementation uses Woodbury to reduce to a 2x2 inverse over the
    two nuisance coefficients ``(a, b)``.

    Returns a dict with keys

        ``ell, a_hat, b_hat, alpha_plus, alpha_minus, mismatch_ratio,
        n_plus, n_minus, sigma2_used, score_phys``.
    """
    # 1) shift +/- sidebands
    Yp = _shift_spectrum(Vp, +float(q_dy), +float(q_dx), Vp_spatial, shift_basis)
    Ym = _shift_spectrum(Vm, -float(q_dy), -float(q_dx), Vm_spatial, shift_basis)

    if u_nonzero_mask is None:
        u_nonzero_mask = np.abs(U) > 0

    # 2) valid pixel mask
    valid_p = (
        np.asarray(base_mask, dtype=bool)
        & (np.asarray(weights, dtype=np.float64) > 0.0)
        & (np.abs(Yp) > 0.0)
        & u_nonzero_mask
    )
    valid_m = (
        np.asarray(base_mask, dtype=bool)
        & (np.asarray(weights, dtype=np.float64) > 0.0)
        & (np.abs(Ym) > 0.0)
        & u_nonzero_mask
    )
    valid = valid_p & valid_m

    n_p = int(np.count_nonzero(valid_p))
    n_m = int(np.count_nonzero(valid_m))
    if int(np.count_nonzero(valid)) < 64:
        return {
            "ell": float("-inf"),
            "a_hat": 0.0 + 0.0j,
            "b_hat": 0.0 + 0.0j,
            "alpha_plus": 0.0 + 0.0j,
            "alpha_minus": 0.0 + 0.0j,
            "mismatch_ratio": 0.0,
            "n_plus": int(n_p),
            "n_minus": int(n_m),
            "sigma2_used": 0.0,
            "score_phys": 0.0,
            "valid_size": 0,
        }

    # 3) sqrt(w)-weighted stacked y, x_a, x_b
    w = np.asarray(weights, dtype=np.float64)
    sqw = np.sqrt(w[valid])
    Uv = U[valid]
    Yp_v = Yp[valid]
    Ym_v = Ym[valid]

    # y = [Y+ ; Y-*]
    y = np.concatenate([sqw * Yp_v, sqw * np.conj(Ym_v)])
    # x_a = [U ; U*],  x_b = [U ; -U*]
    xa = np.concatenate([sqw * Uv, sqw * np.conj(Uv)])
    xb = np.concatenate([sqw * Uv, -sqw * np.conj(Uv)])
    X = np.stack([xa, xb], axis=1)  # (2N, 2)

    # Inner products
    # G = X^H X (2x2), h = X^H y (2,)
    G = X.conj().T @ X  # (2,2) complex but Hermitian
    h = X.conj().T @ y  # (2,)

    # 4) Auto-estimate sigma2 if not given: use the per-band LS residual.
    # alpha_LS_p = <U, Yp> / <|U|^2>  on valid_p; analog for Ym.
    if sigma2 is None:
        Uv_all_p = U[valid_p]
        Yp_all = Yp[valid_p]
        w_p = w[valid_p]
        uu_p = float(np.sum(w_p * (np.abs(Uv_all_p) ** 2)))
        uy_p = np.sum(w_p * np.conj(Uv_all_p) * Yp_all)
        alpha_ls_p = uy_p / (uu_p + 1e-30)
        resid_p = np.abs(Yp_all - alpha_ls_p * Uv_all_p) ** 2
        den_norm_p = float(np.sum(w_p)) + 1e-30
        sig2_p = float(np.sum(w_p * resid_p) / den_norm_p)

        Uv_all_m = U[valid_m]
        Ym_all = Ym[valid_m]
        w_m = w[valid_m]
        uu_m = float(np.sum(w_m * (np.abs(Uv_all_m) ** 2)))
        uy_m = np.sum(w_m * np.conj(Uv_all_m) * Ym_all)
        alpha_ls_m = uy_m / (uu_m + 1e-30)
        resid_m = np.abs(Ym_all - alpha_ls_m * Uv_all_m) ** 2
        den_norm_m = float(np.sum(w_m)) + 1e-30
        sig2_m = float(np.sum(w_m * resid_m) / den_norm_m)

        sigma2_used = max(1e-12, 0.5 * (sig2_p + sig2_m))
    else:
        sigma2_used = float(max(1e-12, sigma2))

    # 5) Woodbury-reduced evidence
    ta2 = float(max(1e-12, tau_a2))
    tb2 = float(max(1e-12, tau_b2))
    Lambda_inv = np.array([[1.0 / ta2, 0.0], [0.0, 1.0 / tb2]], dtype=np.complex128)
    Lambda = np.array([[ta2, 0.0], [0.0, tb2]], dtype=np.complex128)

    A = Lambda_inv + G / sigma2_used
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        Ainv = np.linalg.pinv(A)

    gain = float(np.real(h.conj() @ (Ainv @ h)) / (sigma2_used ** 2))

    # penalty = Re log det( I + Lambda G / sigma2 )  (uses full Hermitian form)
    det_arg = np.eye(2, dtype=np.complex128) + (Lambda @ G) / sigma2_used
    try:
        sign, logdet = np.linalg.slogdet(det_arg)
        sign_ok = bool(np.abs(sign) > 0.0) if np.iscomplexobj(sign) else bool(sign != 0)
        if (not sign_ok) or (not np.isfinite(np.real(logdet))):
            penalty = 1e18
        else:
            penalty = float(np.real(logdet))
    except Exception:
        penalty = 1e18

    ell = float(gain - penalty)

    # 6) Theta MAP and alpha_+/-
    theta_map = (Ainv @ h) / sigma2_used
    a_hat = complex(theta_map[0])
    b_hat = complex(theta_map[1])
    alpha_plus = complex(a_hat + b_hat)
    alpha_minus = complex(np.conj(a_hat - b_hat))
    abs_a = float(abs(a_hat))
    mismatch_ratio = float(abs(b_hat) / (abs_a + 1e-12))

    # Also compute the physical coherence magnitude for QC (on 'valid').
    sqw2 = np.sqrt(w[valid])
    Uv2 = U[valid]
    Yp_v2 = Yp[valid]
    Ym_v2 = Ym[valid]
    uu_s = float(np.sum((sqw2 ** 2) * (np.abs(Uv2) ** 2)))
    vv_s = float(
        np.sum((sqw2 ** 2) * (np.abs(Yp_v2) ** 2))
        + np.sum((sqw2 ** 2) * (np.abs(Ym_v2) ** 2))
    )
    c_plus = np.sum((sqw2 ** 2) * np.conj(Uv2) * Yp_v2)
    c_minus = np.sum((sqw2 ** 2) * np.conj(Uv2) * Ym_v2)
    num_phys = abs(c_plus + np.conj(c_minus)) ** 2
    den_phys = (2.0 * uu_s) * vv_s + 1e-30
    score_phys = float(num_phys / den_phys)

    return {
        "ell": ell,
        "a_hat": a_hat,
        "b_hat": b_hat,
        "alpha_plus": alpha_plus,
        "alpha_minus": alpha_minus,
        "mismatch_ratio": mismatch_ratio,
        "n_plus": int(n_p),
        "n_minus": int(n_m),
        "sigma2_used": float(sigma2_used),
        "score_phys": float(score_phys),
        "valid_size": int(np.count_nonzero(valid)),
    }


# ============================================================================
# Subpixel refinement with Hessian negative-definite check
# ============================================================================


def _subpixel_refine_with_hessian(
    U: np.ndarray,
    Vp: np.ndarray,
    Vm: np.ndarray,
    base_mask: np.ndarray,
    weights: np.ndarray,
    q_init: Tuple[float, float],
    objective: str,
    iters: int = 3,
    h0: float = 1.0,
    hessian_tol: float = 1e-8,
    max_step_factor: float = 0.75,
    tau_a2: float = 0.05,
    tau_b2: float = 0.005,
    sigma2: Optional[float] = None,
    Vp_spatial: Optional[np.ndarray] = None,
    Vm_spatial: Optional[np.ndarray] = None,
    shift_basis: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    u_nonzero_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, bool]:
    """Refine ``q_init`` subpixel using a 2D quadratic fit.

    The scalar function refined depends on ``objective``:

    * ``free_coherence`` — legacy coherence score (VP SSE form).
    * ``phys_coherence`` — physical conjugate-sideband coherence score.
    * ``phys_evidence``  — log-evidence ``ell``.

    Returns ``(qy, qx, hessian_negdef)`` where ``hessian_negdef`` is True
    if the final accepted step was the Newton step of a negative-definite
    quadratic; otherwise it falls back to the best sampled point.
    """

    def f_at(qy: float, qx: float) -> float:
        if objective == "phys_evidence":
            out = _eval_evidence_phys_for_q(
                U=U,
                Vp=Vp,
                Vm=Vm,
                base_mask=base_mask,
                weights=weights,
                q_dy=float(qy),
                q_dx=float(qx),
                tau_a2=tau_a2,
                tau_b2=tau_b2,
                sigma2=sigma2,
                Vp_spatial=Vp_spatial,
                Vm_spatial=Vm_spatial,
                shift_basis=shift_basis,
                u_nonzero_mask=u_nonzero_mask,
            )
            v = float(out.get("ell", float("-inf")))
            return v if np.isfinite(v) else -1e18
        if objective == "phys_coherence":
            out = _eval_evidence_phys_for_q(
                U=U,
                Vp=Vp,
                Vm=Vm,
                base_mask=base_mask,
                weights=weights,
                q_dy=float(qy),
                q_dx=float(qx),
                tau_a2=tau_a2,
                tau_b2=tau_b2,
                sigma2=sigma2,
                Vp_spatial=Vp_spatial,
                Vm_spatial=Vm_spatial,
                shift_basis=shift_basis,
                u_nonzero_mask=u_nonzero_mask,
            )
            v = float(out.get("score_phys", 0.0))
            return v if np.isfinite(v) else -1e18
        # default: free_coherence via legacy exact eval
        s, _sse, _ap, _am, _rp, _rm, _np_, _nm_ = _eval_objective_for_q(
            U=U,
            Vp=Vp,
            Vm=Vm,
            base_mask=base_mask,
            weights_base=weights,
            q_dy=float(qy),
            q_dx=float(qx),
            Vp_spatial=Vp_spatial,
            Vm_spatial=Vm_spatial,
            shift_basis=shift_basis,
            u_nonzero_mask=u_nonzero_mask,
        )
        return float(s) if np.isfinite(s) else -1e18

    qy, qx = float(q_init[0]), float(q_init[1])
    h = float(h0)
    best_qy, best_qx = qy, qx
    best_f = float("-inf")
    hess_negdef_final = False

    for _it in range(int(iters)):
        offsets = [
            (0.0, 0.0),
            (+h, 0.0), (-h, 0.0), (0.0, +h), (0.0, -h),
            (+h, +h), (+h, -h), (-h, +h), (-h, -h),
        ]
        fvals = [f_at(qy + dy, qx + dx) for (dy, dx) in offsets]
        fvals = [float(v) if np.isfinite(v) else -1e18 for v in fvals]

        # Track best sampled point
        imax = int(np.argmax(fvals))
        if fvals[imax] > best_f:
            best_f = float(fvals[imax])
            best_qy = qy + float(offsets[imax][0])
            best_qx = qx + float(offsets[imax][1])

        # Fit f ≈ a*x^2 + b*y^2 + c*x*y + d*x + e*y + f0  (x=dy, y=dx)
        A = np.zeros((len(offsets), 6), dtype=np.float64)
        for i, (x, y) in enumerate(offsets):
            A[i, :] = [x * x, y * y, x * y, x, y, 1.0]
        bvec = np.asarray(fvals, dtype=np.float64)

        accepted_newton = False
        try:
            coef, *_ = np.linalg.lstsq(A, bvec, rcond=None)
            a, bq, c, d, e, _f0 = [float(v) for v in coef]
            Hmat = np.array([[2.0 * a, c], [c, 2.0 * bq]], dtype=np.float64)
            g = np.array([d, e], dtype=np.float64)

            eigvals = np.linalg.eigvalsh(Hmat)
            is_neg_def = bool(np.all(eigvals < -float(hessian_tol)))
            if is_neg_def and np.linalg.cond(Hmat) < 1e8:
                delta = -np.linalg.solve(Hmat, g)
                # Trust-region clip
                step_cap = float(max_step_factor) * h
                norm = float(np.linalg.norm(delta))
                if norm > step_cap and norm > 0.0:
                    delta = delta * (step_cap / norm)
                qy = qy + float(delta[0])
                qx = qx + float(delta[1])
                hess_negdef_final = True
                accepted_newton = True
        except Exception:
            accepted_newton = False

        if not accepted_newton:
            qy, qx = best_qy, best_qx
            hess_negdef_final = False

        h *= 0.5

    # Final: keep the best of Newton-end and best sampled
    f_end = f_at(qy, qx)
    if f_end >= best_f:
        return float(qy), float(qx), bool(hess_negdef_final)
    return float(best_qy), float(best_qx), False


# ============================================================================
# Main entry points
# ============================================================================


def estimate_q_vp_ev_single_dir(
    bands: Dict[BandKey, np.ndarray],
    theta: int,
    otf: np.ndarray,
    q0: Optional[Tuple[float, float]] = None,
    # Objective
    objective: str = "phys_evidence",
    # Phase A robustness
    min_overlap_frac: float = 0.20,
    annular_prior: bool = True,
    q_expected_px: Optional[float] = None,
    q_band_px: float = 15.0,
    sigma_q_prior: float = 10.0,
    require_negative_hessian: bool = True,
    hessian_tol: float = 1e-8,
    # Wiener / weighting
    wiener_rel: float = 1e-2,
    h_weight_power: float = 1.0,
    # Phase E scale fusion
    gamma_schedule: Tuple[float, ...] = (0.0, 0.25),
    scale_weights: Optional[Tuple[float, ...]] = None,
    # Phase C top-K
    top_k: int = 10,
    exclusion_radius: int = 5,
    # Phase D evidence
    tau_a2: float = 0.05,
    tau_b2: float = 0.005,
    sigma2: Optional[float] = None,
    # general
    search_radius: float = 6.0,
    coarse_step: float = 1.0,
    smooth_iters: int = 1,
    subpixel_refine: bool = True,
    subpixel_iters: int = 3,
    subpixel_h0: float = 1.0,
    otf_amp_thresh: float = 0.05,
    circle_frac: float = 0.98,
    center_mask_ratio_otf: float = 0.10,
    inner_frac: float = 0.0,
    debug: bool = False,
) -> VPEvQCEstimate:
    """Single-direction EVP-SIM estimator.

    Modes
    -----
    * ``objective='free_coherence'``: legacy VP coherence objective with all
      Phase A robustness patches (no Phase B/D).
    * ``objective='phys_coherence'``: swap the score to the hard
      conjugate-sideband coherence. Subpixel refinement uses the same score.
    * ``objective='phys_evidence'``: use the Bayesian evidence Woodbury
      formula for ranking and subpixel refinement.

    The scale fusion is applied to the *candidate-generation* score map only;
    refinement always uses the exact objective.
    """
    obj_key = str(objective).strip().lower()
    if obj_key not in ("free_coherence", "phys_coherence", "phys_evidence"):
        raise ValueError(
            f"objective must be one of free_coherence/phys_coherence/phys_evidence, got {objective}"
        )

    B0 = np.asarray(bands[(theta, 0)], dtype=np.complex128)
    Bp = np.asarray(bands[(theta, +1)], dtype=np.complex128)
    Bm = np.asarray(bands[(theta, -1)], dtype=np.complex128)
    H_otf = np.asarray(otf, dtype=np.complex128)

    Hh, Ww = B0.shape
    cy, cx = Hh // 2, Ww // 2

    Habs = np.abs(H_otf)
    Hmax = float(np.max(Habs)) + 1e-30
    mask_otf = Habs > (float(otf_amp_thresh) * Hmax)
    otf_radius_px = _mask_radius_px(mask_otf)
    inner_frac_otf = _inner_frac_from_otf_ratio(
        shape=B0.shape,
        circle_frac=float(circle_frac),
        otf_radius_px=float(otf_radius_px),
        center_mask_ratio_otf=float(center_mask_ratio_otf),
    )
    inner_frac_eff = float(max(float(inner_frac), float(inner_frac_otf)))

    base_mask = _circle_mask(B0.shape, frac=circle_frac, inner_frac=inner_frac_eff) & mask_otf

    # Wiener-regularized equalization to object proxies
    Habs2 = (Habs ** 2).astype(np.float64)
    lam_reg = float(max(0.0, float(wiener_rel)) * float(np.max(Habs2)))
    denom = Habs2 + lam_reg + 1e-30
    Hconj = np.conj(H_otf)

    U = np.zeros_like(B0)
    Vp = np.zeros_like(Bp)
    Vm = np.zeros_like(Bm)
    U[mask_otf] = (B0[mask_otf] * Hconj[mask_otf]) / denom[mask_otf]
    Vp[mask_otf] = (Bp[mask_otf] * Hconj[mask_otf]) / denom[mask_otf]
    Vm[mask_otf] = (Bm[mask_otf] * Hconj[mask_otf]) / denom[mask_otf]
    u_nonzero_mask = np.abs(U) > 0

    # Default initializer
    if q0 is None:
        q0 = estimate_q_initial_peak(
            Bp, Bm, circle_frac=circle_frac, inner_frac=max(inner_frac_eff, 0.05)
        )
    q0_dy, q0_dx = float(q0[0]), float(q0[1])

    # Build legal mask (uses overlap from smallest gamma; it is gamma-invariant)
    min_overlap = int(max(64, round(float(min_overlap_frac) * float(np.count_nonzero(base_mask)))))

    # q_min/q_max from annular prior
    q_min_hard: Optional[float] = None
    q_max_hard: Optional[float] = None
    if bool(annular_prior) and q_expected_px is not None and float(q_expected_px) > 0.0:
        q_min_hard = max(1.0, float(q_expected_px) - float(q_band_px))
        q_max_hard = float(q_expected_px) + float(q_band_px)
    else:
        q_min_hard = 4.0  # min global shift
        q_max_hard = 0.49 * float(min(Hh, Ww))

    # ------------------------------------------------------------------
    # Phase E: scale fusion — compute a normalized z-score map per gamma
    # ------------------------------------------------------------------
    gammas = tuple(float(g) for g in (gamma_schedule or (0.0,)))
    if scale_weights is None:
        if len(gammas) == 1:
            scale_weights = (1.0,)
        elif len(gammas) == 2:
            scale_weights = (0.7, 0.3)
        else:
            # equal weighting for more than 2 scales
            scale_weights = tuple(1.0 / len(gammas) for _ in gammas)
    assert len(scale_weights) == len(gammas)

    z_maps: List[np.ndarray] = []
    n_map_ref: Optional[np.ndarray] = None
    n_neg_ref: Optional[np.ndarray] = None
    per_scale_peaks: List[Dict[str, float]] = []
    for gamma in gammas:
        w_g = _weights_v3(
            shape=B0.shape,
            base_mask=base_mask,
            H=H_otf,
            lam_reg=lam_reg,
            beta_high=float(gamma),
            h_weight_power=float(h_weight_power),
            circle_frac=float(circle_frac),
        )
        uv_p, uu_p, vv_p, n_p_map = _fast_maps_components_v3(U, Vp, base_mask, mask_otf, w_g)
        uv_m, uu_m, vv_m, n_m_map = _fast_maps_components_v3(U, Vm, base_mask, mask_otf, w_g)
        uv_m_neg = _negq_map(uv_m)
        uu_m_neg = _negq_map(uu_m)
        vv_m_neg = _negq_map(vv_m)
        n_neg_map = _negq_map(n_m_map)

        if obj_key == "free_coherence":
            S = _score_free(uv_p, uu_p, vv_p, uv_m_neg, uu_m_neg, vv_m_neg)
        else:
            # Use phys_coherence for candidate generation even if final
            # objective is phys_evidence (evidence is computed per-candidate).
            S = _score_phys(uv_p, uu_p, vv_p, uv_m_neg, uu_m_neg, vv_m_neg)

        if int(max(0, int(smooth_iters))) > 0:
            S = _blur3x3_wrap(S, iters=int(max(0, int(smooth_iters))))

        # build legal mask at this scale (overlap thresholds only; annular
        # constraint is applied outside since it does not depend on gamma)
        legal = _legal_q_mask(
            shape=B0.shape,
            n_map=n_p_map,
            n_neg=n_neg_map,
            min_overlap=float(min_overlap),
            q_min=q_min_hard,
            q_max=q_max_hard,
        )
        Z, med, mad = _robust_zscore_map(S, legal)
        z_maps.append(Z)

        if n_map_ref is None:
            n_map_ref = n_p_map
            n_neg_ref = n_neg_map

        # record peak at this scale for QC
        flat = int(np.argmax(np.where(np.isfinite(Z), Z, -np.inf)))
        yb, xb = np.unravel_index(flat, (Hh, Ww))
        per_scale_peaks.append(
            {"gamma": float(gamma), "z": float(Z[yb, xb]), "dy": float(yb - cy), "dx": float(xb - cx)}
        )

    # Fuse
    Z_fused = np.zeros_like(z_maps[0])
    for w, Z in zip(scale_weights, z_maps):
        # Replace -inf by large negative to keep sum finite where any scale is illegal
        Zf = np.where(np.isfinite(Z), Z, -1e18)
        Z_fused = Z_fused + float(w) * Zf

    # Final legal mask uses overlap at the smallest gamma (reference)
    assert n_map_ref is not None and n_neg_ref is not None
    legal_final = _legal_q_mask(
        shape=B0.shape,
        n_map=n_map_ref,
        n_neg=n_neg_ref,
        min_overlap=float(min_overlap),
        q_min=q_min_hard,
        q_max=q_max_hard,
    )
    Z_fused = np.where(legal_final, Z_fused, -np.inf)

    # ------------------------------------------------------------------
    # Phase C: top-K candidate generation
    # ------------------------------------------------------------------
    candidates = _topk_local_maxima(
        Z_fused,
        legal_final,
        k=int(max(1, top_k)),
        exclusion_radius=int(max(1, exclusion_radius)),
    )
    n_cand = len(candidates)

    # Prepare subpixel helpers once
    shift_basis = _cached_shift_basis(B0.shape)
    Vp_spatial = ifft2c(Vp)
    Vm_spatial = ifft2c(Vm)

    # Weights to use for refinement: low-gamma weights (most robust)
    w_ref = _weights_v3(
        shape=B0.shape,
        base_mask=base_mask,
        H=H_otf,
        lam_reg=lam_reg,
        beta_high=float(gammas[0]),
        h_weight_power=float(h_weight_power),
        circle_frac=float(circle_frac),
    )

    if n_cand == 0:
        # Completely degenerate case: fall back to initializer
        candidates = [
            {"dy": float(round(q0_dy)), "dx": float(round(q0_dx)), "z": 0.0},
        ]
        n_cand = 1

    def _soft_prior_penalty(qy: float, qx: float) -> float:
        """Soft annular prior log term. Returns *negative* penalty in log-units
        matching the score scale (via z MAD == 1). A large sigma_q makes this
        effectively inactive."""
        if not (bool(annular_prior) and q_expected_px is not None and float(q_expected_px) > 0.0):
            return 0.0
        q_rad = float(np.hypot(qy, qx))
        sig = max(float(sigma_q_prior), 1e-6)
        return -0.5 * ((q_rad - float(q_expected_px)) ** 2) / (sig ** 2)

    # ------------------------------------------------------------------
    # Refine every candidate and compute a final score
    # ------------------------------------------------------------------
    refined: List[Dict[str, Any]] = []
    for c in candidates:
        dy_i = float(c["dy"])  # integer-valued but stored as float
        dx_i = float(c["dx"])

        qy_s = dy_i
        qx_s = dx_i
        hess_ok = True

        if bool(subpixel_refine):
            qy_s, qx_s, hess_ok = _subpixel_refine_with_hessian(
                U=U,
                Vp=Vp,
                Vm=Vm,
                base_mask=base_mask,
                weights=w_ref,
                q_init=(dy_i, dx_i),
                objective=obj_key,
                iters=int(subpixel_iters),
                h0=float(subpixel_h0),
                hessian_tol=float(hessian_tol),
                tau_a2=float(tau_a2),
                tau_b2=float(tau_b2),
                sigma2=sigma2,
                Vp_spatial=Vp_spatial,
                Vm_spatial=Vm_spatial,
                shift_basis=shift_basis,
                u_nonzero_mask=u_nonzero_mask,
            )
            if bool(require_negative_hessian) and not hess_ok:
                # Refinement did not yield a negative-definite quadratic fit
                # (i.e. the local model was not a clean maximum). Fall back
                # to the integer candidate so that downstream ranking is not
                # contaminated by a subpixel step taken under an ill-posed
                # local model. ``hess_ok=False`` is preserved on the
                # candidate so QC still reports the issue.
                qy_s = float(dy_i)
                qx_s = float(dx_i)

        # Exact evaluations at the refined q for QC and for final ranking
        ev = _eval_evidence_phys_for_q(
            U=U,
            Vp=Vp,
            Vm=Vm,
            base_mask=base_mask,
            weights=w_ref,
            q_dy=float(qy_s),
            q_dx=float(qx_s),
            tau_a2=float(tau_a2),
            tau_b2=float(tau_b2),
            sigma2=sigma2,
            Vp_spatial=Vp_spatial,
            Vm_spatial=Vm_spatial,
            shift_basis=shift_basis,
            u_nonzero_mask=u_nonzero_mask,
        )
        # Also get legacy-style free-coherence QC (rho_+, rho_-, n_+, n_-)
        s_free, vp_sse_f, a_p_free, a_m_free, rho_p_f, rho_m_f, n_p_f, n_m_f = _eval_objective_for_q(
            U=U,
            Vp=Vp,
            Vm=Vm,
            base_mask=base_mask,
            weights_base=w_ref,
            q_dy=float(qy_s),
            q_dx=float(qx_s),
            Vp_spatial=Vp_spatial,
            Vm_spatial=Vm_spatial,
            shift_basis=shift_basis,
            u_nonzero_mask=u_nonzero_mask,
        )

        # Final scalar for ranking
        if obj_key == "phys_evidence":
            rank_score = float(ev["ell"]) if np.isfinite(ev["ell"]) else -1e18
        elif obj_key == "phys_coherence":
            rank_score = float(ev["score_phys"])
        else:
            rank_score = float(s_free) if np.isfinite(s_free) else -1e18

        # Add soft annular prior to ranking (not to the score map)
        prior_pen = _soft_prior_penalty(qy_s, qx_s)
        rank_total = rank_score + float(prior_pen)

        refined.append(
            {
                "q_dy": float(qy_s),
                "q_dx": float(qx_s),
                "rank_score": float(rank_total),
                "raw_score": float(rank_score),
                "q_prior": float(prior_pen),
                "ev": ev,
                "free": {
                    "score": float(s_free),
                    "vp_sse": float(vp_sse_f),
                    "alpha_plus": complex(a_p_free),
                    "alpha_minus": complex(a_m_free),
                    "rho_plus": float(rho_p_f),
                    "rho_minus": float(rho_m_f),
                    "n_plus": int(n_p_f),
                    "n_minus": int(n_m_f),
                },
                "z_peak": float(c.get("z", 0.0)),
                "hess_ok": bool(hess_ok),
            }
        )

    # Rank by total rank_score (descending)
    refined.sort(key=lambda r: r["rank_score"], reverse=True)
    best = refined[0]

    # Posterior entropy over top-K (softmax with T=1)
    if len(refined) > 1:
        scores_arr = np.asarray([r["rank_score"] for r in refined], dtype=np.float64)
        # median-scale temperature for numerical stability
        s_fin = scores_arr[np.isfinite(scores_arr)]
        if s_fin.size > 0:
            scale = max(1.0, float(np.std(s_fin)) if np.std(s_fin) > 0 else 1.0)
        else:
            scale = 1.0
        # Use normalized logits
        logits = (scores_arr - np.max(scores_arr[np.isfinite(scores_arr)])) / scale
        logits = np.where(np.isfinite(logits), logits, -1e9)
        ex = np.exp(logits)
        if np.sum(ex) > 0:
            p = ex / float(np.sum(ex))
            p = np.where(p > 0, p, 1e-30)
            posterior_entropy = float(-np.sum(p * np.log(p)))
        else:
            posterior_entropy = 0.0
    else:
        posterior_entropy = 0.0

    # z_peak and z_gap (from fused z-map)
    # Use the raw z of top-1 and top-2 candidates.
    z_peak_val = float(candidates[0]["z"]) if len(candidates) > 0 else 0.0
    if len(candidates) >= 2:
        z_gap_val = float(candidates[0]["z"] - candidates[1]["z"])
    else:
        z_gap_val = 0.0

    # Confidence: a simple monotone function of the z gap.
    # (Guaranteed in [0, 1], saturates for large gaps.)
    confidence = float(np.tanh(max(0.0, z_gap_val) / 4.0))

    q_radius = float(np.hypot(best["q_dy"], best["q_dx"]))

    # Final outputs
    a_p_final = complex(best["ev"]["alpha_plus"]) if obj_key != "free_coherence" else complex(best["free"]["alpha_plus"])
    a_m_final = complex(best["ev"]["alpha_minus"]) if obj_key != "free_coherence" else complex(best["free"]["alpha_minus"])

    debug_payload: Optional[Dict[str, Any]] = None
    if bool(debug):
        debug_payload = {
            "version": "ev1",
            "theta": int(theta),
            "q0": [float(q0_dy), float(q0_dx)],
            "objective": obj_key,
            "gamma_schedule": list(gammas),
            "scale_weights": list(scale_weights),
            "q_expected_px": None if q_expected_px is None else float(q_expected_px),
            "q_band_px": float(q_band_px),
            "annular_prior": bool(annular_prior),
            "n_candidates": int(n_cand),
            "candidates": [
                {
                    "q_dy": float(r["q_dy"]),
                    "q_dx": float(r["q_dx"]),
                    "rank_score": float(r["rank_score"]),
                    "raw_score": float(r["raw_score"]),
                    "q_prior": float(r["q_prior"]),
                    "z_peak": float(r["z_peak"]),
                    "hess_ok": bool(r["hess_ok"]),
                    "mismatch_ratio": float(r["ev"].get("mismatch_ratio", 0.0)),
                }
                for r in refined
            ],
            "z_fused_shape": list(Z_fused.shape),
            "min_overlap": int(min_overlap),
            "per_scale_peaks": per_scale_peaks,
        }

    return VPEvQCEstimate(
        q_dy=float(best["q_dy"]),
        q_dx=float(best["q_dx"]),
        alpha_plus=a_p_final,
        alpha_minus=a_m_final,
        score=float(best["raw_score"]),
        vp_sse=float(best["free"]["vp_sse"]),
        rho_plus=float(best["free"]["rho_plus"]),
        rho_minus=float(best["free"]["rho_minus"]),
        n_plus=int(best["free"]["n_plus"]),
        n_minus=int(best["free"]["n_minus"]),
        peak_score=float(best["raw_score"]),
        second_score=(float(refined[1]["raw_score"]) if len(refined) >= 2 else 0.0),
        search_radius_used=float(search_radius),
        objective=obj_key,
        confidence=float(confidence),
        posterior_entropy=float(posterior_entropy),
        z_peak=float(z_peak_val),
        z_gap=float(z_gap_val),
        q_radius=float(q_radius),
        q_prior_penalty=float(best["q_prior"]),
        used_global=False,
        n_candidates=int(n_cand),
        hessian_negdef=bool(best["hess_ok"]),
        alpha_mismatch_ratio=float(best["ev"].get("mismatch_ratio", 0.0)),
        a_physical=complex(best["ev"].get("a_hat", 0.0 + 0.0j)),
        b_mismatch=complex(best["ev"].get("b_hat", 0.0 + 0.0j)),
        refined=bool(subpixel_refine),
        version="ev1",
        debug=debug_payload,
    )


def estimate_q_vp_ev(
    bands: Dict[BandKey, np.ndarray],
    otf: np.ndarray,
    q0_per_dir: Optional[np.ndarray] = None,
    **kwargs: Any,
) -> Tuple[np.ndarray, Dict[int, VPEvQCEstimate]]:
    """Run EVP-SIM on all directions present in ``bands``.

    Parameters
    ----------
    bands : dict
        Demodulated bands keyed by ``(theta, sigma)``.
    otf : np.ndarray
        Detection OTF, same shape as each band.
    q0_per_dir : np.ndarray of shape (n_angles, 2), optional
        Initial (qy, qx) seed per direction. If ``None``, each direction is
        seeded from the OTF-masked cross-correlation peak.
    **kwargs
        Forwarded to :func:`estimate_q_vp_ev_single_dir`.

    Returns
    -------
    q_pix : np.ndarray of shape (n_angles, 2)
        Estimated shift vectors in pixels.
    qc : dict[int, VPEvQCEstimate]
        Per-direction QC payload keyed by theta index.
    """
    thetas = sorted({int(k[0]) for k in bands.keys()})
    n_angles = len(thetas)
    q_pix = np.zeros((n_angles, 2), dtype=np.float64)
    qc: Dict[int, VPEvQCEstimate] = {}
    for i, theta in enumerate(thetas):
        q0 = None
        if q0_per_dir is not None:
            q0 = (float(q0_per_dir[i, 0]), float(q0_per_dir[i, 1]))
        est = estimate_q_vp_ev_single_dir(bands=bands, theta=theta, otf=otf, q0=q0, **kwargs)
        q_pix[i, 0] = est.q_dy
        q_pix[i, 1] = est.q_dx
        qc[int(theta)] = est
    return q_pix, qc


__all__ = [
    "VPEvQCEstimate",
    "estimate_q_vp_ev",
    "estimate_q_vp_ev_single_dir",
]
