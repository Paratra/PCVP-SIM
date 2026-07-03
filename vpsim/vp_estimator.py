from __future__ import annotations

"""VP-SIM: Variable-projection parameter estimation for 2D-SIM.

This module implements a practical VP (variable projection) estimator for the
illumination shift vectors q (one per orientation) and the complex sideband
scalars (which encode modulation depth + absolute phase) from **demodulated**
2D-SIM bands.

The core idea is:
  * After 3-phase demodulation we have frequency-domain bands B0, B+, B-.
  * After dividing by the detection OTF H (or an approximation), the specimen
    spectrum term cancels, and the shifted sidebands become *scalar multiples*
    of the baseband in the overlap region.
  * For a candidate shift q, we can solve the best complex scalar α in closed
    form (weighted least squares). The remaining objective is a scalar function
    of q only, which we minimize by a coarse-to-fine grid search.

The implementation is designed for synthetic experiments and for integration
into the user's existing SIM toolbox.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple, Optional, Any

import numpy as np

from .recon import fourier_shift_spectrum, radial_map
from .fft_utils import fft2c, ifft2c


BandKey = Tuple[int, int]  # (theta, sigma)


@dataclass
class VPQCEstimate:
    """QC/diagnostic outputs for VP-SIM per direction."""

    q_dy: float
    q_dx: float
    alpha_plus: complex
    alpha_minus: complex
    # Search objective and diagnostics
    score: float
    vp_sse: float
    rho_plus: float
    rho_minus: float
    n_plus: int
    n_minus: int
    # Bookkeeping
    beta_high_used: float = 0.0
    refined: bool = False

    # v3 extra QC
    psr_ratio: float = 0.0
    psr_z: float = 0.0
    peak_score: float = 0.0
    second_score: float = 0.0
    search_radius_used: float = 0.0
    version: str = "v3"
    debug: Optional[Dict[str, Any]] = None


    @property
    def modulation_depth(self) -> float:
        # Ideal: alpha_± = (m/2) * exp(±i phi)
        return float(abs(self.alpha_plus) + abs(self.alpha_minus))

    @property
    def abs_phase(self) -> float:
        # Estimate φ from the two sideband scalars.
        # If α_-≈conj(α_+) then φ≈arg(α_+).
        ph_p = float(np.angle(self.alpha_plus))
        ph_m = float(np.angle(self.alpha_minus))
        # robust combine: φ = 0.5*(ph_p - ph_m)
        return float(0.5 * _wrap_to_pi(ph_p - ph_m))


def _wrap_to_pi(x: float) -> float:
    return float((x + np.pi) % (2.0 * np.pi) - np.pi)


def _circle_mask(shape: Tuple[int, int], frac: float = 0.98, inner_frac: float = 0.0) -> np.ndarray:
    H, W = int(shape[0]), int(shape[1])
    rad = radial_map((H, W))
    r_max = 0.5 * float(min(H, W)) * float(frac)
    r_max = max(r_max, 1.0)
    mask = rad <= r_max
    if inner_frac and inner_frac > 0.0:
        mask &= (rad >= float(inner_frac) * r_max)
    return mask


def _mask_radius_px(mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or not np.any(m):
        return 1.0
    h, w = m.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.nonzero(m)
    rr = np.sqrt((yy.astype(np.float64) - float(cy)) ** 2 + (xx.astype(np.float64) - float(cx)) ** 2)
    if rr.size == 0:
        return 1.0
    return float(max(1.0, np.max(rr)))


def _inner_frac_from_otf_ratio(
    shape: Tuple[int, int],
    circle_frac: float,
    otf_radius_px: float,
    center_mask_ratio_otf: float,
) -> float:
    h, w = int(shape[0]), int(shape[1])
    r_max = max(1.0, 0.5 * float(min(h, w)) * float(circle_frac))
    r_inner = max(0.0, float(center_mask_ratio_otf)) * max(1.0, float(otf_radius_px))
    return float(np.clip(r_inner / r_max, 0.0, 0.95))


def estimate_q_initial_peak(
    Bp: np.ndarray,
    Bm: np.ndarray,
    circle_frac: float = 0.98,
    inner_frac: float = 0.10,
) -> Tuple[float, float]:
    """Crude q initializer from spectral peaks.

    This mimics the *idea* of the ROI UI peak pick in ``recon_utils``, but
    runs fully automatically using a global argmax on |B±|.

    Returns
    -------
    q_dy, q_dx : float
        Pixel shifts in the same convention as ``align_bands``:
        B+ is shifted by (+q), B- by (−q).
    """
    Bp = np.asarray(Bp)
    Bm = np.asarray(Bm)
    H, W = Bp.shape
    cy, cx = H // 2, W // 2

    mask = _circle_mask((H, W), frac=circle_frac, inner_frac=inner_frac)

    Ap = np.abs(Bp)
    Am = np.abs(Bm)

    # Avoid NaNs
    Ap = np.where(np.isfinite(Ap), Ap, 0.0)
    Am = np.where(np.isfinite(Am), Am, 0.0)

    yp, xp = np.unravel_index(int(np.argmax(Ap * mask)), (H, W))
    ym, xm = np.unravel_index(int(np.argmax(Am * mask)), (H, W))

    v_plus = np.array([float(yp - cy), float(xp - cx)], dtype=np.float64)
    v_minus = np.array([float(ym - cy), float(xm - cx)], dtype=np.float64)

    # Symmetric estimate: q ≈ (v_plus - v_minus)/2.
    q = 0.5 * (v_plus - v_minus)
    return float(q[0]), float(q[1])


def _vp_project(u: np.ndarray, v: np.ndarray, w: np.ndarray, eps: float = 1e-12) -> Tuple[complex, float, float]:
    """Variable projection for scalar complex regression.

    Solve: min_α Σ w |v - α u|^2.

    Returns
    -------
    alpha : complex
        Optimal complex scalar.
    obj : float
        Optimal objective value at alpha.
    rho : float
        Weighted coherence in [0,1].
    """
    # Flatten
    u = u.ravel()
    v = v.ravel()
    w = w.ravel().astype(np.float64, copy=False)

    # guard
    if u.size == 0:
        return 0.0 + 0.0j, float("inf"), 0.0

    # Inner products
    uu = float(np.sum(w * (np.abs(u) ** 2)))
    if uu <= eps:
        return 0.0 + 0.0j, float("inf"), 0.0

    uv = np.sum(w * np.conj(u) * v)
    vv = float(np.sum(w * (np.abs(v) ** 2)))

    alpha = uv / (uu + eps)
    # J* = vv - |uv|^2 / uu
    obj = float(vv - (np.abs(uv) ** 2) / (uu + eps))

    rho = float(np.abs(uv) / (np.sqrt((uu + eps) * (vv + eps)))) if vv > 0 else 0.0
    return alpha, obj, rho


def _eval_objective_for_q(
    U: np.ndarray,
    Vp: np.ndarray,
    Vm: np.ndarray,
    base_mask: np.ndarray,
    weights_base: np.ndarray,
    q_dy: float,
    q_dx: float,
    Vp_spatial: Optional[np.ndarray] = None,
    Vm_spatial: Optional[np.ndarray] = None,
    shift_basis: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    u_nonzero_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, complex, complex, float, float, int, int]:
    """Evaluate a *coherence-based* VP score at a candidate q.

    We still compute the variable-projection (VP) closed-form complex scalars
    ``alpha_±`` (encoding modulation depth + absolute phase), but the **search
    objective** is not the raw VP SSE. Instead, we maximize the weighted
    coherence (normalized correlation)

        score(q) = rho_+(q)^2 + rho_-(q)^2,

    which is far less sensitive to the "energy bias" of the unnormalized SSE
    in low-SNR shot-noise regimes.
    """

    # Shift sidebands into object coordinates.
    # Fast path for subpixel refinement: reuse precomputed spatial-domain
    # sidebands and shape-grid basis to avoid redundant ifft/mesh construction.
    if (Vp_spatial is not None) and (Vm_spatial is not None) and (shift_basis is not None):
        yy_over_h, xx_over_w = shift_basis
        phase = np.exp(-1j * 2.0 * np.pi * (float(q_dy) * yy_over_h + float(q_dx) * xx_over_w))
        Vps = fft2c(Vp_spatial * phase)
        Vms = fft2c(Vm_spatial * np.conj(phase))
    else:
        Vps = fourier_shift_spectrum(Vp, (q_dy, q_dx))
        Vms = fourier_shift_spectrum(Vm, (-q_dy, -q_dx))

    # Valid overlap masks (exclude pixels where shifted band is zeroed by OTF mask)
    if u_nonzero_mask is None:
        u_nonzero_mask = np.abs(U) > 0
    valid_p = base_mask & (np.abs(Vps) > 0) & u_nonzero_mask
    valid_m = base_mask & (np.abs(Vms) > 0) & u_nonzero_mask

    n_p = int(np.count_nonzero(valid_p))
    n_m = int(np.count_nonzero(valid_m))
    if n_p < 64 or n_m < 64:
        # Too little overlap, treat as invalid.
        return float("-inf"), float("inf"), 0.0 + 0.0j, 0.0 + 0.0j, 0.0, 0.0, n_p, n_m

    # Same weights structure for both, but restrict to valid pixels
    wp = weights_base[valid_p]
    wm = weights_base[valid_m]

    alpha_p, obj_p, rho_p = _vp_project(U[valid_p], Vps[valid_p], wp)
    alpha_m, obj_m, rho_m = _vp_project(U[valid_m], Vms[valid_m], wm)

    # VP SSE (kept for diagnostics) and coherence score for search
    vp_sse = float(obj_p + obj_m)
    score = float((rho_p * rho_p) + (rho_m * rho_m))
    return score, vp_sse, alpha_p, alpha_m, rho_p, rho_m, n_p, n_m


# ============================================================================
# VP-SIM q-estimation: FFT-map search + subpixel refinement + Wiener weighting
# ============================================================================

def _corr2c(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Centered circular cross-correlation via FFT.

    Returns r such that r[cy+dy,cx+dx] = Σ conj(A[k]) * B[k+(dy,dx)] (circular).
    """
    return ifft2c(np.conj(fft2c(A)) * fft2c(B))


def _negq_map(M: np.ndarray) -> np.ndarray:
    """Map transform: out(q) = M(-q) in the centered shift convention."""
    out = np.flip(np.flip(M, axis=0), axis=1)
    # For even sizes, centered coordinates require a +1 roll after flip.
    if (M.shape[0] % 2) == 0:
        out = np.roll(out, 1, axis=0)
    if (M.shape[1] % 2) == 0:
        out = np.roll(out, 1, axis=1)
    return out


def _blur3x3_wrap(img: np.ndarray, iters: int = 1) -> np.ndarray:
    """Fast 3x3 binomial blur with wrap boundary (Gaussian-like)."""
    out = np.asarray(img, dtype=np.float64)
    if iters <= 0:
        return out
    for _ in range(int(iters)):
        p = np.pad(out, ((1, 1), (1, 1)), mode="wrap")
        out = (
            (p[0:-2, 0:-2] + 2.0 * p[0:-2, 1:-1] + p[0:-2, 2:])
            + (2.0 * p[1:-1, 0:-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:])
            + (p[2:, 0:-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        ) / 16.0
    return out


def _peak_to_sidelobe_ratio(
    score: np.ndarray,
    peak_yx: Tuple[int, int],
    excl_radius: int = 3,
    eps: float = 1e-12,
) -> Tuple[float, float, float]:
    """Compute PSR metrics: (ratio, zscore, second_peak)."""
    H, W = score.shape
    y0, x0 = int(peak_yx[0]), int(peak_yx[1])
    yy, xx = np.ogrid[:H, :W]
    # circular distance in index space (wrap-aware) is messy; but for our use
    # (peak far from boundary), Euclidean index distance is fine.
    mask = (yy - y0) ** 2 + (xx - x0) ** 2 >= int(excl_radius) ** 2
    sidelobe = score[mask]
    if sidelobe.size == 0:
        return 0.0, 0.0, 0.0
    second = float(np.max(sidelobe))
    ratio = float(float(score[y0, x0]) / (second + eps))
    mu = float(np.mean(sidelobe))
    sd = float(np.std(sidelobe)) + eps
    z = float((float(score[y0, x0]) - mu) / sd)
    return ratio, z, second


def _weights_v3(
    shape: Tuple[int, int],
    base_mask: np.ndarray,
    H: np.ndarray,
    lam_reg: float,
    beta_high: float,
    h_weight_power: float,
    circle_frac: float,
) -> np.ndarray:
    """Composite weighting for VP-SIM-v3.

    w = (rad_norm^beta_high) * (|H|^2 / (|H|^2 + lam_reg))^h_weight_power
    """
    Habs2 = (np.abs(H) ** 2).astype(np.float64)
    denom = Habs2 + float(lam_reg)
    # in [0,1]
    hgain = np.where(denom > 0, Habs2 / denom, 0.0)

    rad = radial_map(shape).astype(np.float64)
    r_max = 0.5 * float(min(shape)) * float(circle_frac)
    r_max = max(r_max, 1.0)
    rad_norm = np.clip(rad / r_max, 0.0, 1.0)

    w = (rad_norm ** float(beta_high)) * (hgain ** float(h_weight_power))
    w = np.where(np.isfinite(w), w, 0.0)
    # zero outside base mask (optional but reduces numerical noise)
    w = w * base_mask.astype(np.float64)
    return w.astype(np.float64, copy=False)


def _fast_maps_v3(
    U: np.ndarray,
    V: np.ndarray,
    base_mask: np.ndarray,
    mask_v: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (rho_map, alpha_map, sse_map, n_map) for one sideband.

    The maps are functions of an *integer* shift q.
    """
    # Ensure dtypes
    Uc = np.asarray(U, dtype=np.complex128)
    Vc = np.asarray(V, dtype=np.complex128)
    w = np.asarray(weights, dtype=np.float64)

    Mu = base_mask.astype(np.float64)
    Mv = mask_v.astype(np.float64)

    # Components
    A = (w * Mu) * Uc  # correlation uses conj(A)
    Duu = (w * Mu) * (np.abs(Uc) ** 2)
    Bw = (w * Mu)

    uv_map = _corr2c(A, Vc)
    uu_map = np.real(_corr2c(Duu, Mv))
    vv_map = np.real(_corr2c(Bw, (np.abs(Vc) ** 2)))
    n_map = np.real(_corr2c(Mu, Mv))

    eps = 1e-12
    uu_pos = np.maximum(uu_map, 0.0)
    vv_pos = np.maximum(vv_map, 0.0)

    denom = np.sqrt((uu_pos + eps) * (vv_pos + eps))
    rho = np.where(denom > 0, np.abs(uv_map) / denom, 0.0)
    rho = np.where(np.isfinite(rho), rho, 0.0)

    alpha = uv_map / (uu_pos + eps)
    # VP SSE: vv - |uv|^2/uu
    sse = vv_pos - (np.abs(uv_map) ** 2) / (uu_pos + eps)
    sse = np.where(np.isfinite(sse), sse, np.inf)

    return rho.astype(np.float64), alpha, sse.astype(np.float64), n_map.astype(np.float64)


def _select_best_integer_q_v3(
    rho_p: np.ndarray,
    rho_m: np.ndarray,
    n_map: np.ndarray,
    q0: Tuple[float, float],
    search_radius: float,
    coarse_step: float,
    min_overlap: int,
    smooth_iters: int = 0,
    fallback_global: bool = True,
    min_global_shift: float = 4.0,
) -> Tuple[int, int, Dict[str, float]]:
    """Pick best integer q around q0 (with optional fallback global search)."""
    import math
    H, W = rho_p.shape
    cy, cx = H // 2, W // 2

    q0_dy, q0_dx = float(q0[0]), float(q0[1])
    step = int(max(1, round(float(coarse_step))))
    rad = float(search_radius)

    # Combined score map (for optional smoothing / global search)
    rho_m_neg = _negq_map(rho_m)
    n_neg = _negq_map(n_map)
    score_map = (rho_p ** 2) + (rho_m_neg ** 2)
    score_map = np.where(np.isfinite(score_map), score_map, 0.0)

    if smooth_iters and smooth_iters > 0:
        score_map_sm = _blur3x3_wrap(score_map, iters=int(smooth_iters))
    else:
        score_map_sm = score_map

    # Helper to index by (dy,dx)
    def _idx(dy: int, dx: int) -> Tuple[int, int]:
        return (cy + int(dy)) % H, (cx + int(dx)) % W

    # Local window search
    best_score = float("-inf")
    best_dy = int(round(q0_dy))
    best_dx = int(round(q0_dx))

    # Record candidate scores for PSR
    cand_scores = []
    # window bounds (integer)
    dy_min = int(math.floor(q0_dy - rad))
    dy_max = int(math.ceil(q0_dy + rad))
    dx_min = int(math.floor(q0_dx - rad))
    dx_max = int(math.ceil(q0_dx + rad))

    for dy in range(dy_min, dy_max + 1, step):
        for dx in range(dx_min, dx_max + 1, step):
            if (float(dy) - q0_dy) ** 2 + (float(dx) - q0_dx) ** 2 > rad * rad:
                continue
            yp, xp = _idx(dy, dx)
            ym, xm = _idx(-dy, -dx)

            n_p = int(round(float(n_map[yp, xp])))
            n_m = int(round(float(n_map[ym, xm])))
            if n_p < int(min_overlap) or n_m < int(min_overlap):
                continue

            s = float(score_map_sm[yp, xp])
            cand_scores.append((s, dy, dx))
            if s > best_score:
                best_score = s
                best_dy, best_dx = int(dy), int(dx)

    used_global = False

    # Fallback: global search if local window is too ambiguous/low-score
    if (not cand_scores) and fallback_global:
        best_score = float("-inf")

    if fallback_global and (not cand_scores or best_score < 0.10):
        used_global = True
        # global candidate mask in shift-coordinates
        yy, xx = np.indices((H, W))
        dy = yy.astype(np.float64) - float(cy)
        dx = xx.astype(np.float64) - float(cx)
        r2 = dy * dy + dx * dx
        r_max = (0.49 * float(min(H, W))) ** 2
        r_min = float(min_global_shift) ** 2

        valid = (r2 >= r_min) & (r2 <= r_max)
        valid &= (n_map >= float(min_overlap)) & (n_neg >= float(min_overlap))

        # Use unsmoothed map for global argmax? We keep smoothed for robustness.
        score_for_pick = np.where(valid, score_map_sm, -np.inf)
        flat = int(np.argmax(score_for_pick))
        yb, xb = np.unravel_index(flat, (H, W))
        best_dy = int(yb - cy)
        best_dx = int(xb - cx)
        best_score = float(score_map[yb, xb])  # report raw score

        # rebuild local candidate list around best for PSR metrics
        cand_scores = []
        for dy in range(best_dy - 2 * step, best_dy + 2 * step + 1, step):
            for dx in range(best_dx - 2 * step, best_dx + 2 * step + 1, step):
                yp, xp = _idx(dy, dx)
                s = float(score_map_sm[yp, xp])
                cand_scores.append((s, dy, dx))

    # Compute PSR on the *smoothed* score map, but report also raw peak/second.
    yp, xp = _idx(best_dy, best_dx)
    ratio, z, second = _peak_to_sidelobe_ratio(score_map_sm, (yp, xp), excl_radius=3)
    extra = {
        "peak_score": float(score_map[yp, xp]),
        "second_score": float(second),
        "psr_ratio": float(ratio),
        "psr_z": float(z),
        "used_global": float(1.0 if used_global else 0.0),
    }
    return int(best_dy), int(best_dx), extra


@lru_cache(maxsize=32)
def _cached_shift_basis(shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Return cached (y/H, x/W) grids for phase-ramp spectrum shifts."""
    h, w = int(shape[0]), int(shape[1])
    y = np.arange(h, dtype=np.float64) / float(max(1, h))
    x = np.arange(w, dtype=np.float64) / float(max(1, w))
    yy_over_h, xx_over_w = np.meshgrid(y, x, indexing="ij")
    return yy_over_h, xx_over_w


def _subpixel_refine_quadratic_v3(
    U: np.ndarray,
    Vp: np.ndarray,
    Vm: np.ndarray,
    base_mask: np.ndarray,
    weights: np.ndarray,
    q_init: Tuple[float, float],
    iters: int = 2,
    h0: float = 0.25,
    return_trace: bool = False,
    Vp_spatial: Optional[np.ndarray] = None,
    Vm_spatial: Optional[np.ndarray] = None,
    shift_basis: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    u_nonzero_mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, Optional[list[Dict[str, Any]]]]:
    """Local subpixel refinement by fitting a 2D quadratic to the VP score."""
    qy, qx = float(q_init[0]), float(q_init[1])
    h = float(h0)
    best_qy, best_qx = qy, qx
    best_score = float("-inf")
    trace: Optional[list[Dict[str, Any]]] = [] if bool(return_trace) else None

    for it in range(int(iters)):
        offsets = [
            (0.0, 0.0),
            (+h, 0.0), (-h, 0.0), (0.0, +h), (0.0, -h),
            (+h, +h), (+h, -h), (-h, +h), (-h, -h),
        ]
        fvals = []
        for dy_off, dx_off in offsets:
            s, _, _, _, _, _, _, _ = _eval_objective_for_q(
                U=U,
                Vp=Vp,
                Vm=Vm,
                base_mask=base_mask,
                weights_base=weights,
                q_dy=float(qy + dy_off),
                q_dx=float(qx + dx_off),
                Vp_spatial=Vp_spatial,
                Vm_spatial=Vm_spatial,
                shift_basis=shift_basis,
                u_nonzero_mask=u_nonzero_mask,
            )
            if not np.isfinite(s):
                s = -1e9
            fvals.append(float(s))

        if trace is not None:
            samples = []
            for (dy_off, dx_off), sval in zip(offsets, fvals):
                samples.append(
                    {
                        "dy_off": float(dy_off),
                        "dx_off": float(dx_off),
                        "score": float(sval),
                    }
                )
            trace.append(
                {
                    "iter": int(it),
                    "center_q_dy": float(qy),
                    "center_q_dx": float(qx),
                    "step_h": float(h),
                    "samples": samples,
                }
            )

        # keep track of best evaluated point (safety)
        imax = int(np.argmax(fvals))
        if fvals[imax] > best_score:
            best_score = float(fvals[imax])
            best_qy = qy + float(offsets[imax][0])
            best_qx = qx + float(offsets[imax][1])

        # Fit quadratic: f = a x^2 + b y^2 + c xy + d x + e y + f0,
        # with x=dy, y=dx.
        A = np.zeros((len(offsets), 6), dtype=np.float64)
        bvec = np.asarray(fvals, dtype=np.float64)
        for i, (x, y) in enumerate(offsets):
            A[i, :] = [x * x, y * y, x * y, x, y, 1.0]
        try:
            coef, *_ = np.linalg.lstsq(A, bvec, rcond=None)
            a, bq, c, d, e, _f0 = [float(v) for v in coef]
            Hmat = np.array([[2.0 * a, c], [c, 2.0 * bq]], dtype=np.float64)
            g = np.array([d, e], dtype=np.float64)

            # The search objective is a MAXIMIZATION of the coherence score,
            # so a valid Newton step requires a negative-definite Hessian
            # (i.e. the local quadratic is a maximum, not a minimum/saddle).
            # Without this check, a positive-definite local fit would drive
            # the Newton step toward a nearby minimum and bias the subpixel
            # result by up to ~h0 px per iteration before falling back.
            eigvals = np.linalg.eigvalsh(Hmat)
            is_neg_def = bool(np.all(eigvals < -1e-12))
            if is_neg_def and np.linalg.cond(Hmat) < 1e6:
                delta = -np.linalg.solve(Hmat, g)
                dy_step, dx_step = float(delta[0]), float(delta[1])
                # clamp step to local region
                dy_step = float(np.clip(dy_step, -h, h))
                dx_step = float(np.clip(dx_step, -h, h))
                qy = qy + dy_step
                qx = qx + dx_step
            else:
                # fallback: move to best sampled point (covers ill-conditioned
                # Hessian and the non-negative-definite case where Newton
                # would walk in the wrong direction).
                qy, qx = best_qy, best_qx
        except Exception:
            qy, qx = best_qy, best_qx

        h *= 0.5

    return float(qy), float(qx), trace


def estimate_q_vp_single_dir(
    bands: Dict[BandKey, np.ndarray],
    theta: int,
    otf: np.ndarray,
    q0: Optional[Tuple[float, float]] = None,
    # masks / weights
    otf_amp_thresh: float = 0.05,
    circle_frac: float = 0.98,
    inner_frac: float = 0.0,
    center_mask_ratio_otf: float = 0.10,
    otf_radius_px: Optional[float] = None,
    beta_high: float = 1.0,
    two_stage: bool = True,
    rho_refine_min: float = 0.0,
    # search
    search_radius: float = 10.0,
    coarse_step: float = 1.0,
    # v3-specific
    wiener_rel: float = 1e-3,
    h_weight_power: float = 1.0,
    smooth_iters: int = 1,
    min_overlap_frac: float = 0.10,
    psr_refine_min: float = 0.0,
    subpixel_refine: bool = True,
    subpixel_iters: int = 6,
    subpixel_h0: float = 1.0,
    return_debug: bool = False,
) -> VPQCEstimate:
    """Estimate q for one direction using FFT-map VP search + subpixel refinement.

    Note
    ----
    Default subpixel reach ~ 2*h0 = 2.0 px. This must exceed 0.5 px (the maximum
    offset of the integer peak from the continuous optimum). Prior defaults
    (h0=0.25, iters=2) only allowed 0.375 px reach which caused the subpixel
    stage to clamp at the boundary when the integer peak was ~0.5 px off truth,
    yielding a .375 pixel granularity bias near the OTF cutoff.
    """
    import math  # local import to avoid polluting global namespace

    B0 = np.asarray(bands[(theta, 0)], dtype=np.complex128)
    Bp = np.asarray(bands[(theta, +1)], dtype=np.complex128)
    Bm = np.asarray(bands[(theta, -1)], dtype=np.complex128)
    H = np.asarray(otf, dtype=np.complex128)

    Habs = np.abs(H)
    Hmax = float(np.max(Habs)) + 1e-30
    mask_otf = Habs > (float(otf_amp_thresh) * Hmax)
    otf_radius_used = (
        float(otf_radius_px)
        if (otf_radius_px is not None and np.isfinite(float(otf_radius_px)) and float(otf_radius_px) > 0.0)
        else _mask_radius_px(mask_otf)
    )
    inner_frac_otf = _inner_frac_from_otf_ratio(
        shape=B0.shape,
        circle_frac=float(circle_frac),
        otf_radius_px=float(otf_radius_used),
        center_mask_ratio_otf=float(center_mask_ratio_otf),
    )
    inner_frac_eff = float(max(float(inner_frac), float(inner_frac_otf)))

    # Base region in object coordinates (where we compare aligned bands)
    base_mask = _circle_mask(B0.shape, frac=circle_frac, inner_frac=inner_frac_eff) & mask_otf

    # Wiener-like regularized "deconvolution" into object-space proxies
    Habs2 = (Habs ** 2).astype(np.float64)
    lam_reg = float(max(0.0, float(wiener_rel)) * float(np.max(Habs2)))
    denom = Habs2 + lam_reg + 1e-30
    Hconj = np.conj(H)
    wiener_gain_map = np.where(denom > 0.0, Habs2 / denom, 0.0).astype(np.float64)

    U = np.zeros_like(B0)
    Vp0 = np.zeros_like(Bp)
    Vm0 = np.zeros_like(Bm)
    U[mask_otf] = (B0[mask_otf] * Hconj[mask_otf]) / denom[mask_otf]
    Vp0[mask_otf] = (Bp[mask_otf] * Hconj[mask_otf]) / denom[mask_otf]
    Vm0[mask_otf] = (Bm[mask_otf] * Hconj[mask_otf]) / denom[mask_otf]
    u_nonzero_mask = np.abs(U) > 0

    # Default initializer (only used as a local prior; global fallback exists)
    if q0 is None:
        q0 = estimate_q_initial_peak(Bp, Bm, circle_frac=circle_frac, inner_frac=max(inner_frac_eff, 0.05))
    q0_dy, q0_dx = float(q0[0]), float(q0[1])

    def _score_maps_from_rho(rho_p_map: np.ndarray, rho_m_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raw = (rho_p_map ** 2) + (_negq_map(rho_m_map) ** 2)
        raw = np.where(np.isfinite(raw), raw, 0.0).astype(np.float64, copy=False)
        if int(max(0, int(smooth_iters))) > 0:
            smooth = _blur3x3_wrap(raw, iters=int(max(0, int(smooth_iters))))
        else:
            smooth = raw
        return raw, np.asarray(smooth, dtype=np.float64)

    # Stage-1 weights (robust)
    w0 = _weights_v3(
        shape=B0.shape,
        base_mask=base_mask,
        H=H,
        lam_reg=lam_reg,
        beta_high=0.0,
        h_weight_power=h_weight_power,
        circle_frac=circle_frac,
    )

    # Fast maps for stage-1
    rho_p0, alpha_p0, sse_p0, n_map0 = _fast_maps_v3(U, Vp0, base_mask, mask_otf, w0)
    rho_m0, alpha_m0, sse_m0, _n_map_dummy = _fast_maps_v3(U, Vm0, base_mask, mask_otf, w0)
    rho_p_stage1 = np.asarray(rho_p0, dtype=np.float64)
    rho_m_stage1 = np.asarray(rho_m0, dtype=np.float64)
    score_map_stage1_raw, score_map_stage1_sm = _score_maps_from_rho(rho_p0, rho_m0)
    n_map_stage1 = np.asarray(n_map0, dtype=np.float64)

    # overlap threshold
    min_overlap = int(max(64, round(float(min_overlap_frac) * float(np.count_nonzero(base_mask)))))

    # Pick best integer q in a window around q0 (with global fallback)
    dy_i, dx_i, extra0 = _select_best_integer_q_v3(
        rho_p=rho_p0,
        rho_m=rho_m0,
        n_map=n_map0,
        q0=(q0_dy, q0_dx),
        search_radius=float(search_radius),
        coarse_step=float(coarse_step),
        min_overlap=int(min_overlap),
        smooth_iters=int(max(0, int(smooth_iters))),
        fallback_global=True,
        min_global_shift=4.0,
    )
    extra_stage1 = dict(extra0)

    # Read stage-1 QC at chosen integer
    Hh, Ww = B0.shape
    cy, cx = Hh // 2, Ww // 2
    yp, xp = (cy + dy_i) % Hh, (cx + dx_i) % Ww
    ym, xm = (cy - dy_i) % Hh, (cx - dx_i) % Ww

    rho_p_i = float(rho_p0[yp, xp])
    rho_m_i = float(rho_m0[ym, xm])
    score_i = float((rho_p_i * rho_p_i) + (rho_m_i * rho_m_i))

    # Decide whether to do stage-2 (high-frequency emphasis) + subpixel refine
    do_stage2 = bool(two_stage) and float(beta_high) > 0.0 and float(min(rho_p_i, rho_m_i)) >= float(rho_refine_min)
    do_subpix = bool(subpixel_refine) and float(min(rho_p_i, rho_m_i)) >= float(rho_refine_min) and float(extra0.get("psr_ratio", 0.0)) >= float(psr_refine_min)

    beta_used = 0.0
    qy0, qx0 = float(dy_i), float(dx_i)
    stage2_q_int: Optional[Tuple[float, float]] = None
    score_map_stage2_raw: Optional[np.ndarray] = None
    score_map_stage2_sm: Optional[np.ndarray] = None
    n_map_stage2: Optional[np.ndarray] = None
    rho_p_stage2: Optional[np.ndarray] = None
    rho_m_stage2: Optional[np.ndarray] = None
    extra_stage2: Optional[Dict[str, float]] = None
    subpixel_trace: Optional[list[Dict[str, Any]]] = None
    extra_used = dict(extra_stage1)

    # Optional stage-2: recompute maps with beta_high and re-pick integer q near stage-1 solution
    if do_stage2:
        beta_used = float(beta_high)
        w1 = _weights_v3(
            shape=B0.shape,
            base_mask=base_mask,
            H=H,
            lam_reg=lam_reg,
            beta_high=float(beta_high),
            h_weight_power=h_weight_power,
            circle_frac=circle_frac,
        )
        rho_p1, alpha_p1, sse_p1, n_map1 = _fast_maps_v3(U, Vp0, base_mask, mask_otf, w1)
        rho_m1, alpha_m1, sse_m1, _ = _fast_maps_v3(U, Vm0, base_mask, mask_otf, w1)
        rho_p_stage2 = np.asarray(rho_p1, dtype=np.float64)
        rho_m_stage2 = np.asarray(rho_m1, dtype=np.float64)
        score_map_stage2_raw, score_map_stage2_sm = _score_maps_from_rho(rho_p1, rho_m1)
        n_map_stage2 = np.asarray(n_map1, dtype=np.float64)

        # re-center on stage-1 peak (integer) and use a small window (max 2 px or 0.25*search_radius)
        rad2 = max(2.0, 0.25 * float(search_radius))
        dy_i2, dx_i2, extra1 = _select_best_integer_q_v3(
            rho_p=rho_p1,
            rho_m=rho_m1,
            n_map=n_map1,
            q0=(float(dy_i), float(dx_i)),
            search_radius=float(rad2),
            coarse_step=1.0,
            min_overlap=int(min_overlap),
            smooth_iters=int(max(0, int(smooth_iters))),
            fallback_global=False,
        )
        qy0, qx0 = float(dy_i2), float(dx_i2)
        stage2_q_int = (float(dy_i2), float(dx_i2))
        extra_stage2 = dict(extra1)
        extra_used = dict(extra_stage2)
        # Replace maps for output alpha/rho extraction
        rho_p0, alpha_p0, sse_p0, n_map0 = rho_p1, alpha_p1, sse_p1, n_map1
        rho_m0, alpha_m0, sse_m0 = rho_m1, alpha_m1, sse_m1

        # update integer QC for gating
        yp, xp = (cy + int(round(qy0))) % Hh, (cx + int(round(qx0))) % Ww
        ym, xm = (cy - int(round(qy0))) % Hh, (cx - int(round(qx0))) % Ww
        rho_p_i = float(rho_p0[yp, xp])
        rho_m_i = float(rho_m0[ym, xm])
        score_i = float((rho_p_i * rho_p_i) + (rho_m_i * rho_m_i))

    # Subpixel refinement using exact VP objective (phase-ramp shift)
    if do_subpix:
        # Precompute shift helpers once per direction.
        # This avoids repeated ifft/mesh work inside iterative subpixel refinement.
        shift_basis = _cached_shift_basis(B0.shape)
        Vp0_sp = ifft2c(Vp0)
        Vm0_sp = ifft2c(Vm0)

        weights_exact = w0 if beta_used == 0.0 else _weights_v3(
            shape=B0.shape,
            base_mask=base_mask,
            H=H,
            lam_reg=lam_reg,
            beta_high=float(beta_used),
            h_weight_power=h_weight_power,
            circle_frac=circle_frac,
        )
        qy_ref, qx_ref, subpixel_trace = _subpixel_refine_quadratic_v3(
            U=U,
            Vp=Vp0,
            Vm=Vm0,
            base_mask=base_mask,
            weights=weights_exact,
            q_init=(qy0, qx0),
            iters=int(subpixel_iters),
            h0=float(subpixel_h0),
            return_trace=bool(return_debug),
            Vp_spatial=Vp0_sp,
            Vm_spatial=Vm0_sp,
            shift_basis=shift_basis,
            u_nonzero_mask=u_nonzero_mask,
        )
        qy0, qx0 = float(qy_ref), float(qx_ref)

        # Final exact evaluation
        score_f, vp_sse_f, a_p, a_m, rho_p_f, rho_m_f, n_p_f, n_m_f = _eval_objective_for_q(
            U=U,
            Vp=Vp0,
            Vm=Vm0,
            base_mask=base_mask,
            weights_base=weights_exact,
            q_dy=float(qy0),
            q_dx=float(qx0),
            Vp_spatial=Vp0_sp,
            Vm_spatial=Vm0_sp,
            shift_basis=shift_basis,
            u_nonzero_mask=u_nonzero_mask,
        )
        debug_payload: Optional[Dict[str, Any]] = None
        if bool(return_debug):
            stage1_extra = {
                "peak_score": float(extra_stage1.get("peak_score", 0.0)),
                "second_score": float(extra_stage1.get("second_score", 0.0)),
                "psr_ratio": float(extra_stage1.get("psr_ratio", 0.0)),
                "psr_z": float(extra_stage1.get("psr_z", 0.0)),
                "used_global": bool(float(extra_stage1.get("used_global", 0.0)) > 0.5),
            }
            stage2_extra = None
            if extra_stage2 is not None:
                stage2_extra = {
                    "peak_score": float(extra_stage2.get("peak_score", 0.0)),
                    "second_score": float(extra_stage2.get("second_score", 0.0)),
                    "psr_ratio": float(extra_stage2.get("psr_ratio", 0.0)),
                    "psr_z": float(extra_stage2.get("psr_z", 0.0)),
                    "used_global": bool(float(extra_stage2.get("used_global", 0.0)) > 0.5),
                }
            debug_payload = {
                "version": "v3",
                "theta": int(theta),
                "q0": [float(q0_dy), float(q0_dx)],
                "q_stage1_integer": [float(dy_i), float(dx_i)],
                "q_stage2_integer": [float(stage2_q_int[0]), float(stage2_q_int[1])] if stage2_q_int is not None else None,
                "q_final": [float(qy0), float(qx0)],
                "search_radius": float(search_radius),
                "coarse_step": float(coarse_step),
                "smooth_iters": int(max(0, int(smooth_iters))),
                "min_overlap": int(min_overlap),
                "otf_radius_px": float(otf_radius_used),
                "center_mask_ratio_otf": float(center_mask_ratio_otf),
                "inner_frac_effective": float(inner_frac_eff),
                "rho_refine_min": float(rho_refine_min),
                "psr_refine_min": float(psr_refine_min),
                "do_stage2": bool(do_stage2),
                "do_subpixel": bool(do_subpix),
                "stage1": {
                    "score_map_raw": np.asarray(score_map_stage1_raw, dtype=np.float32),
                    "score_map_smooth": np.asarray(score_map_stage1_sm, dtype=np.float32),
                    "n_map": np.asarray(n_map_stage1, dtype=np.float32),
                    "rho_plus_map": np.asarray(rho_p_stage1, dtype=np.float32),
                    "rho_minus_map": np.asarray(rho_m_stage1, dtype=np.float32),
                    "extra": stage1_extra,
                },
                "stage2": None,
                "subpixel_trace": subpixel_trace if subpixel_trace is not None else [],
                "otf_abs": np.asarray(Habs, dtype=np.float32),
                "mask_otf": np.asarray(mask_otf, dtype=np.uint8),
                "base_mask": np.asarray(base_mask, dtype=np.uint8),
                "wiener_gain_map": np.asarray(wiener_gain_map, dtype=np.float32),
                "bands_abs": {
                    "B0": np.asarray(np.abs(B0), dtype=np.float32),
                    "Bp": np.asarray(np.abs(Bp), dtype=np.float32),
                    "Bm": np.asarray(np.abs(Bm), dtype=np.float32),
                },
            }
            if (
                (score_map_stage2_raw is not None)
                and (score_map_stage2_sm is not None)
                and (n_map_stage2 is not None)
                and (rho_p_stage2 is not None)
                and (rho_m_stage2 is not None)
            ):
                debug_payload["stage2"] = {
                    "score_map_raw": np.asarray(score_map_stage2_raw, dtype=np.float32),
                    "score_map_smooth": np.asarray(score_map_stage2_sm, dtype=np.float32),
                    "n_map": np.asarray(n_map_stage2, dtype=np.float32),
                    "rho_plus_map": np.asarray(rho_p_stage2, dtype=np.float32),
                    "rho_minus_map": np.asarray(rho_m_stage2, dtype=np.float32),
                    "extra": stage2_extra,
                }

        return VPQCEstimate(
            q_dy=float(qy0),
            q_dx=float(qx0),
            alpha_plus=a_p,
            alpha_minus=a_m,
            score=float(score_f),
            vp_sse=float(vp_sse_f),
            rho_plus=float(rho_p_f),
            rho_minus=float(rho_m_f),
            n_plus=int(n_p_f),
            n_minus=int(n_m_f),
            beta_high_used=float(beta_used),
            refined=True,
            psr_ratio=float(extra_used.get("psr_ratio", 0.0)),
            psr_z=float(extra_used.get("psr_z", 0.0)),
            peak_score=float(extra_used.get("peak_score", 0.0)),
            second_score=float(extra_used.get("second_score", 0.0)),
            search_radius_used=float(search_radius),
            version="v3",
            debug=debug_payload,
        )

    # If no subpixel refinement, take integer peak outputs from maps
    dy_int = int(round(qy0))
    dx_int = int(round(qx0))
    yp, xp = (cy + dy_int) % Hh, (cx + dx_int) % Ww
    ym, xm = (cy - dy_int) % Hh, (cx - dx_int) % Ww

    # Extract α, ρ, n, SSE
    a_p = alpha_p0[yp, xp]
    a_m = alpha_m0[ym, xm]
    rho_p = float(rho_p0[yp, xp])
    rho_m = float(rho_m0[ym, xm])
    sse = float(sse_p0[yp, xp] + sse_m0[ym, xm])
    n_p = int(round(float(n_map0[yp, xp])))
    n_m = int(round(float(n_map0[ym, xm])))

    debug_payload = None
    if bool(return_debug):
        stage1_extra = {
            "peak_score": float(extra_stage1.get("peak_score", 0.0)),
            "second_score": float(extra_stage1.get("second_score", 0.0)),
            "psr_ratio": float(extra_stage1.get("psr_ratio", 0.0)),
            "psr_z": float(extra_stage1.get("psr_z", 0.0)),
            "used_global": bool(float(extra_stage1.get("used_global", 0.0)) > 0.5),
        }
        stage2_extra = None
        if extra_stage2 is not None:
            stage2_extra = {
                "peak_score": float(extra_stage2.get("peak_score", 0.0)),
                "second_score": float(extra_stage2.get("second_score", 0.0)),
                "psr_ratio": float(extra_stage2.get("psr_ratio", 0.0)),
                "psr_z": float(extra_stage2.get("psr_z", 0.0)),
                "used_global": bool(float(extra_stage2.get("used_global", 0.0)) > 0.5),
            }
        debug_payload = {
            "version": "v3",
            "theta": int(theta),
            "q0": [float(q0_dy), float(q0_dx)],
            "q_stage1_integer": [float(dy_i), float(dx_i)],
            "q_stage2_integer": [float(stage2_q_int[0]), float(stage2_q_int[1])] if stage2_q_int is not None else None,
            "q_final": [float(dy_int), float(dx_int)],
            "search_radius": float(search_radius),
            "coarse_step": float(coarse_step),
            "smooth_iters": int(max(0, int(smooth_iters))),
            "min_overlap": int(min_overlap),
            "otf_radius_px": float(otf_radius_used),
            "center_mask_ratio_otf": float(center_mask_ratio_otf),
            "inner_frac_effective": float(inner_frac_eff),
            "rho_refine_min": float(rho_refine_min),
            "psr_refine_min": float(psr_refine_min),
            "do_stage2": bool(do_stage2),
            "do_subpixel": bool(do_subpix),
            "stage1": {
                "score_map_raw": np.asarray(score_map_stage1_raw, dtype=np.float32),
                "score_map_smooth": np.asarray(score_map_stage1_sm, dtype=np.float32),
                "n_map": np.asarray(n_map_stage1, dtype=np.float32),
                "rho_plus_map": np.asarray(rho_p_stage1, dtype=np.float32),
                "rho_minus_map": np.asarray(rho_m_stage1, dtype=np.float32),
                "extra": stage1_extra,
            },
            "stage2": None,
            "subpixel_trace": [],
            "otf_abs": np.asarray(Habs, dtype=np.float32),
            "mask_otf": np.asarray(mask_otf, dtype=np.uint8),
            "base_mask": np.asarray(base_mask, dtype=np.uint8),
            "wiener_gain_map": np.asarray(wiener_gain_map, dtype=np.float32),
            "bands_abs": {
                "B0": np.asarray(np.abs(B0), dtype=np.float32),
                "Bp": np.asarray(np.abs(Bp), dtype=np.float32),
                "Bm": np.asarray(np.abs(Bm), dtype=np.float32),
            },
        }
        if (
            (score_map_stage2_raw is not None)
            and (score_map_stage2_sm is not None)
            and (n_map_stage2 is not None)
            and (rho_p_stage2 is not None)
            and (rho_m_stage2 is not None)
        ):
            debug_payload["stage2"] = {
                "score_map_raw": np.asarray(score_map_stage2_raw, dtype=np.float32),
                "score_map_smooth": np.asarray(score_map_stage2_sm, dtype=np.float32),
                "n_map": np.asarray(n_map_stage2, dtype=np.float32),
                "rho_plus_map": np.asarray(rho_p_stage2, dtype=np.float32),
                "rho_minus_map": np.asarray(rho_m_stage2, dtype=np.float32),
                "extra": stage2_extra,
            }

    return VPQCEstimate(
        q_dy=float(dy_int),
        q_dx=float(dx_int),
        alpha_plus=a_p,
        alpha_minus=a_m,
        score=float((rho_p * rho_p) + (rho_m * rho_m)),
        vp_sse=float(sse),
        rho_plus=float(rho_p),
        rho_minus=float(rho_m),
        n_plus=int(n_p),
        n_minus=int(n_m),
        beta_high_used=float(beta_used),
        refined=False,
        psr_ratio=float(extra_used.get("psr_ratio", 0.0)),
        psr_z=float(extra_used.get("psr_z", 0.0)),
        peak_score=float(extra_used.get("peak_score", 0.0)),
        second_score=float(extra_used.get("second_score", 0.0)),
        search_radius_used=float(search_radius),
        version="v3",
        debug=debug_payload,
    )


def estimate_q_vp(
    bands: Dict[BandKey, np.ndarray],
    otf: np.ndarray,
    q0_per_dir: Optional[np.ndarray] = None,
    **kwargs: Any,
) -> Tuple[np.ndarray, Dict[int, VPQCEstimate]]:
    """Estimate q for all directions using VP-SIM.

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
        Forwarded to :func:`estimate_q_vp_single_dir`.

    Returns
    -------
    q_pix : np.ndarray of shape (n_angles, 2)
        Estimated shift vectors in pixels.
    qc : dict[int, VPQCEstimate]
        Per-direction QC payload keyed by theta index.
    """
    thetas = sorted({int(k[0]) for k in bands.keys()})
    n_angles = len(thetas)

    q_pix = np.zeros((n_angles, 2), dtype=np.float64)
    qc: Dict[int, VPQCEstimate] = {}

    for i, theta in enumerate(thetas):
        q0 = None
        if q0_per_dir is not None:
            q0 = (float(q0_per_dir[i, 0]), float(q0_per_dir[i, 1]))
        est = estimate_q_vp_single_dir(bands=bands, theta=theta, otf=otf, q0=q0, **kwargs)
        q_pix[i, 0] = est.q_dy
        q_pix[i, 1] = est.q_dx
        qc[int(theta)] = est

    return q_pix, qc
