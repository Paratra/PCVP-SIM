"""Phase-difference / overlap analysis tooling for CORA-SIM.

Carved out of the legacy ``recon.py``. These functions build the per-pair
overlap masks, complex ratios, weights, and observed differential-phase maps
that feed into the LM aberration fitter in :mod:`vpsim.cora_lm`.

Function bodies are unchanged from the original ``recon.py`` — this is a pure
move.
"""
from __future__ import annotations
from typing import Dict, Tuple, List, Optional
import math
import numpy as np

from .recon import Pair, wrap_to_pi, radial_map, fourier_shift_spectrum


def build_pair_list(base_only: bool = True) -> List[Pair]:
    P = []
    for theta in range(3):
        P.append(((theta,0),(theta,+1)))
        P.append(((theta,0),(theta,-1)))
    if not base_only:
        for theta in range(3):
            P.append(((theta,+1),(theta,-1)))
    return P

def _robust_thresh_from_amp(A: np.ndarray, mask: np.ndarray, kappa: float = 2.5, min_frac: float = 0.0) -> float:
    vals = np.abs(A)[mask]
    if vals.size == 0: return np.inf
    med = np.median(vals); mad = np.median(np.abs(vals - med))
    tau = float(med + kappa * mad)
    if min_frac > 0.0:
        frac = float(np.count_nonzero(vals > tau)) / float(vals.size)
        if frac < float(min_frac):
            perc = 100.0 * (1.0 - float(min_frac))
            tau = float(np.percentile(vals, perc))
    return tau

def compute_overlap_masks(
    Y: Dict[Tuple[int,int], np.ndarray],
    S: np.ndarray,
    pairs: List[Pair],
    kappa: float = 2.5,
    min_band_frac: float = 0.0,
) -> Dict[Pair, np.ndarray]:
    tau: Dict[Tuple[int,int], float] = {}
    for e, Ye in Y.items():
        tau[e] = _robust_thresh_from_amp(Ye, S, kappa=kappa, min_frac=min_band_frac)
    M: Dict[Pair, np.ndarray] = {}
    for l in pairs:
        a,b = l; Ya,Yb = Y[a], Y[b]
        Ma = (np.abs(Ya) > (tau[a] if np.isfinite(tau[a]) else np.inf))
        Mb = (np.abs(Yb) > (tau[b] if np.isfinite(tau[b]) else np.inf))
        M[l] = S & Ma & Mb
    return M


def compute_complex_ratios(
    Y: Dict[Tuple[int,int], np.ndarray],
    pairs: List[Pair],
    eps: float = 1e-12,
    method: str = "complex_ratio",
) -> Dict[Pair, np.ndarray]:
    """Compute object-independent *complex overlap ratios* between aligned SIM bands.

    In CORA-SIM we exploit the spectral redundancy of SIM: in an overlap region, two
    different demodulated/shifted bands observe the *same* specimen spectrum S(k), but
    through *different* regions of the detection OTF.

    For two aligned bands
        Ya(k) = Γa · H(ka) · S(k)
        Yb(k) = Γb · H(kb) · S(k)

    the **robust complex ratio** (Eq. (16) in the manuscript) is
        R_l(k) = Ya(k) Yb*(k) / (|Yb(k)|^2 + ε)
              ≈ (Γa/Γb) · H(ka) / H(kb)

    which cancels the unknown object term S(k) in *both* phase and magnitude.

    Notes
    -----
    * The phase of ``Ya * conj(Yb)`` (cross-power) is also object-independent because
      ``|S(k)|^2`` is real/positive. However, its **magnitude** is object-dependent.
      We therefore use the ratio form by default so that ``|R_l(k)|`` is meaningful.

    Parameters
    ----------
    method:
      - ``"complex_ratio"`` / ``"ratio"`` / ``"robust_ratio"`` (default):
            R = Ya * conj(Yb) / (|Yb|^2 + ε)
      - ``"cross_power"``:  R = Ya * conj(Yb)                 (phase identical; magnitude object-dependent)
      - ``"coherence"``:    R = Ya * conj(Yb) / (|Ya||Yb|+ε)  (bounded magnitude; phase identical)

    Returns
    -------
    R : dict
        Mapping ``pair -> complex map`` on the same Fourier grid as ``Y``.
    """
    method = str(method).lower().strip()
    R: Dict[Pair, np.ndarray] = {}
    for l in pairs:
        a, b = l
        Ya, Yb = Y[a], Y[b]
        if method in ("complex_ratio", "ratio", "robust_ratio"):
            # Robust division by Yb:  Ya/Yb ≈ Ya·Yb* / (|Yb|^2 + eps)
            denom = (np.abs(Yb) ** 2) + float(eps)
            R[l] = (Ya * np.conj(Yb)) / denom
        elif method in ("cross_power", "cross", "crosspower"):
            R[l] = Ya * np.conj(Yb)
        elif method in ("coherence", "coh"):
            denom = (np.abs(Ya) * np.abs(Yb)) + float(eps)
            R[l] = (Ya * np.conj(Yb)) / denom
        else:
            raise ValueError(f"Unknown method '{method}'.")
    return R


def _unwrap_phase_masked(phi: np.ndarray, mask: np.ndarray) -> np.ndarray:
    from collections import deque
    H, W = phi.shape
    out = np.full((H, W), np.nan, dtype=np.float64)
    visited = np.zeros((H, W), dtype=bool)
    coords = np.argwhere(mask)
    for y, x in coords:
        if visited[y, x]:
            continue
        out[y, x] = float(phi[y, x])
        visited[y, x] = True
        q = deque([(int(y), int(x))])
        while q:
            cy, cx = q.popleft()
            base_phi = float(phi[cy, cx])
            base_u = float(out[cy, cx])
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not visited[ny, nx]:
                    dphi = wrap_to_pi(float(phi[ny, nx]) - base_phi)
                    out[ny, nx] = base_u + dphi
                    visited[ny, nx] = True
                    q.append((ny, nx))
    return out

def _unwrap_phase_component(phi: np.ndarray, comp_mask: np.ndarray) -> np.ndarray:
    return _unwrap_phase_masked(phi, comp_mask)

def _unwrap_with_amp_mask(phi: np.ndarray, mask: np.ndarray, amp: np.ndarray, min_keep_frac: float = 0.2) -> np.ndarray:
    out = phi.copy().astype(np.float64)
    work = np.zeros_like(mask, dtype=bool)
    if np.any(mask):
        vals = amp[mask]
        if vals.size > 0:
            thr = float(np.percentile(vals, 100.0 * (1.0 - float(min_keep_frac))))
            work = mask & (amp >= thr)
    if not np.any(work):
        return out
    unwrapped = _unwrap_phase_component(phi, work)
    out[work] = unwrapped[work]
    return out


def compute_observed_phase_diff(
    R: Dict[Pair, np.ndarray],
    M: Dict[Pair, np.ndarray],
    Y: Dict[Tuple[int,int], np.ndarray],
    weights: Optional[Dict[Pair, np.ndarray]] = None,
    cross_pair_beta_zero: bool = True,
    unwrap_phase: bool = True,
    min_unwrap_pixels: int = 64,
    unwrap_min_keep_frac: float = 0.2,
) -> Tuple[Dict[Pair,float], Dict[Pair,np.ndarray]]:
    """Compute observed *differential phase* maps from complex ratios.

    For each pair ``l=(a,b)`` we form a complex ratio map ``R_l(k)`` (already computed
    by :func:`compute_complex_ratios`) and take its argument:

        φ_raw,l(k) = arg(R_l(k)).

    The measurement model contains an unknown **pair-wise constant phase offset**
    ``Δβ_l`` (coming from SIM demodulation factors Γ), so we perform *gauge reduction*
    (Eq. (24) in the manuscript):

        Δβ_l = arg( Σ_{k∈D_l} w_l(k) · exp(i φ_raw,l(k)) )
        ΔΦ_obs,l(k) = wrap( φ_raw,l(k) − Δβ_l )

    Cross-pairs
    -----------
    For the (+1,−1) cross-pairs the manuscript sets ``Δβ_l = 0`` (pure differential
    phase). When ``cross_pair_beta_zero=True`` (default) we follow that convention.

    Parameters
    ----------
    weights:
        Optional per-pixel weight maps ``w_l(k)`` (output of :func:`compute_weights`).
        If provided, they are used in the Δβ_l estimate exactly as above.
        If not provided, we fall back to a simple SNR proxy ``w∝|Ya||Yb|``.

    unwrap_phase:
        Optional spatially-connected phase unwrapping inside each mask. This is mostly
        for visualization/debugging; the LM fit works on wrapped phases.

    Returns
    -------
    deltabeta : dict
        Per-pair constant phase offsets (radians).
    dphi_obs : dict
        Per-pair wrapped differential phase maps (radians).
    """
    deltabeta: Dict[Pair, float] = {}
    dphi_obs: Dict[Pair, np.ndarray] = {}

    Abs = {e: np.abs(Ye) for e, Ye in Y.items()}

    for l, Rl in R.items():
        a, b = l
        mask = M[l]
        phi_raw = np.angle(Rl)

        # Identify (+1,−1) cross-pairs.
        is_cross_pair = (int(a[1]) * int(b[1]) < 0)

        # Default: cross-pairs use Δβ=0 (manuscript convention).
        if is_cross_pair and bool(cross_pair_beta_zero):
            delta_beta = 0.0
        else:
            if weights is not None and l in weights:
                wmap = np.asarray(weights[l], dtype=np.float64)
                if wmap.shape != phi_raw.shape:
                    raise ValueError(f"weights[{l}].shape={wmap.shape} must match phi_raw.shape={phi_raw.shape}")
                w = wmap
            else:
                # Fallback weight: proportional to |Ya||Yb| (high-SNR points dominate).
                amp_pair = Abs[a] * Abs[b]
                w = np.zeros_like(amp_pair, dtype=np.float64)
                if np.any(mask):
                    mval = float(np.max(amp_pair[mask]))
                    if mval > 0:
                        w[mask] = (amp_pair[mask] / mval)

            if np.any(mask) and float(np.sum(w[mask])) > 0:
                z = np.sum(w[mask] * np.exp(1j * phi_raw[mask]))
                delta_beta = float(np.angle(z)) if np.abs(z) > 0 else 0.0
            else:
                delta_beta = 0.0

        deltabeta[l] = float(delta_beta)
        phi = wrap_to_pi(phi_raw - float(delta_beta))

        # Optional spatially-connected unwrapping (mainly for debugging / visualization).
        if unwrap_phase and int(np.count_nonzero(mask)) >= int(min_unwrap_pixels):
            amp_pair = Abs[a] * Abs[b]
            dphi_obs[l] = _unwrap_with_amp_mask(phi, mask, amp_pair, min_keep_frac=unwrap_min_keep_frac)
        else:
            dphi_obs[l] = phi

    return deltabeta, dphi_obs



def compute_weights(
    Y: Dict[Tuple[int,int], np.ndarray],
    M: Dict[Pair, np.ndarray],
    pairs: List[Pair],
    S: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    beta_plus: float = 0.0,
    gamma_pair: float = 0.7,
    eps: float = 1e-12,
    q_pix_per_dir: Optional[np.ndarray] = None,
    wedge_kappa: Optional[float] = None,
    amp_floor: float = 0.0,
    beta_high: float = 0.0,
) -> Dict[Pair,np.ndarray]:
    """
    Build per-pixel weights for each pair.

    Base idea:
      - High SNR pixels should dominate: weight ∝ (|Ya||Yb|)^alpha.
      - Optionally down-weight directions far from the illumination shift direction (wedge).
      - Optionally emphasize higher spatial frequencies via beta_high (useful for AO capture range).

    Parameters
    ----------
    beta_plus:
      legacy low-pass radial taper exponent (beta_plus=0 gives no taper).
      T_low = (1 - (r/rmax)^2)^{beta_plus}
    beta_high:
      high-pass radial taper exponent (beta_high=0 gives no taper).
      T_high = (r/rmax)^{beta_high}
    """
    any_key = next(iter(Y))
    H, W = Y[any_key].shape
    rad = radial_map((H, W))
    if S is not None and np.any(S):
        r_max = float(np.max(rad[S]))
    else:
        r_max = 0.5 * float(min(H, W)) - 1.0
    r_max = max(r_max, 1.0)

    Abs = {e: np.abs(Ye) for e, Ye in Y.items()}
    sizes = {l: int(np.count_nonzero(M[l])) for l in pairs}
    max_size = max(sizes.values()) if sizes else 1

    ang_map = None
    q_array = None
    if wedge_kappa is not None and q_pix_per_dir is not None:
        q_array = np.asarray(q_pix_per_dir, dtype=np.float64)
        if q_array.shape != (3, 2):
            raise ValueError("q_pix_per_dir must be (3,2)")
        cy, cx = H // 2, W // 2
        y = np.arange(H, dtype=np.float64) - cy
        x = np.arange(W, dtype=np.float64) - cx
        yy, xx = np.meshgrid(y, x, indexing="ij")
        ang_map = np.arctan2(yy, xx)

    # radial tapers
    rad_norm = np.clip(rad / r_max, 0.0, 1.0)
    T_low = np.clip(1.0 - rad_norm**2.0, 0.0, None) ** float(beta_plus)
    T_high = (rad_norm ** float(beta_high)) if float(beta_high) != 0.0 else 1.0

    Wdict: Dict[Pair, np.ndarray] = {}
    for l in pairs:
        a, b = l
        mask = M[l]
        prod = Abs[a] * Abs[b]

        denom = float(np.max(prod[mask])) + float(eps) if np.any(mask) else 1.0
        amp_w = np.zeros_like(prod, dtype=np.float64)
        if np.any(mask):
            amp_norm = (prod[mask] / denom)
            if amp_floor > 0.0:
                amp_norm = np.clip(amp_norm, float(amp_floor), None)
            amp_w[mask] = amp_norm ** float(alpha)

        weights = mask.astype(np.float64) * amp_w * T_low * T_high

        # Optional directional wedge weighting (encourages data aligned with q).
        if ang_map is not None and q_array is not None:
            theta = int(a[0])
            q_dy, q_dx = q_array[theta]
            sigma_a = a[1]
            if sigma_a < 0:
                q_dy, q_dx = -q_dy, -q_dx
            mag_q = math.hypot(q_dy, q_dx)
            if mag_q > 1e-9:
                ang_q = math.atan2(q_dy, q_dx)
                wedge = np.abs(np.cos(ang_map - ang_q)) ** float(wedge_kappa)
                wedge = np.clip(wedge, 1e-6, None)
                weights = weights * wedge

        # Pair balancing (avoid domination by the largest-overlap pair).
        zeta = (sizes[l] / (max_size + eps)) ** float(gamma_pair)
        weights = float(zeta) * weights

        # (+1,-1) cross-pairs tend to have larger frequency separation; give them slightly more weight.
        if a[1] * b[1] < 0:
            weights = 2.0 * weights

        Wdict[l] = weights

    return Wdict


def summarize_phase_stats(dphi_obs: Dict[Pair,np.ndarray], Wdict: Dict[Pair,np.ndarray], M: Dict[Pair,np.ndarray], S: Optional[np.ndarray]=None) -> Dict[str,dict]:
    per_pair_stats = []
    total_w = 0.0; total_z = 0.0 + 0.0j; total_chi2 = 0.0; total_count = 0
    Ssize = int(np.count_nonzero(S)) if S is not None else None
    for l,dphi in dphi_obs.items():
        w = Wdict[l]; mask = M[l]
        w_masked = w[mask]; d_masked = dphi[mask]
        cov = int(np.count_nonzero(mask)); z = (w_masked * np.exp(1j*d_masked)).sum() if cov>0 else 0.0+0.0j
        wsum = float(w_masked.sum()); Rw = z/wsum if wsum>0 else 0.0+0.0j
        rho = float(np.abs(Rw)); beta = float(np.angle(Rw))
        chi2 = float((w_masked * (d_masked**2)).sum())
        per_pair_stats.append({"pair": l, "coverage": cov, "coverage_ratio": (cov/Ssize) if Ssize else None, "rho": rho, "beta": beta, "chi2": chi2, "w_sum": wsum})
        total_w += wsum; total_z += z; total_chi2 += chi2; total_count += cov
    Rw_tot = total_z/total_w if total_w>0 else 0.0+0.0j
    agg = {"rho": float(np.abs(Rw_tot)), "beta": float(np.angle(Rw_tot)), "chi2": total_chi2,
           "coverage_total": total_count, "coverage_ratio": (total_count/Ssize) if Ssize else None, "w_sum": total_w}
    return {"per_pair": per_pair_stats, "aggregate": agg}


def make_bands_for_phase_diff(bands: Dict[Tuple[int,int], np.ndarray], q_pix_per_dir: np.ndarray) -> Dict[Tuple[int,int], np.ndarray]:
    """
    Build bands in object-frequency coordinates for phase-difference estimation:
      Y_phase[(theta,0)]  = B0(u)
      Y_phase[(theta,+1)] = B+(u + q)   # single "+q" shift
      Y_phase[(theta,-1)] = B-(u - q)   # single "−q" shift
    This makes arg-ratios equal to arg H(u±q) − arg H(u), consistent with the LM model.
    """
    q_pix_per_dir = np.asarray(q_pix_per_dir, dtype=np.float64)
    if q_pix_per_dir.shape != (3,2):
        raise ValueError("q_pix_per_dir must be shape (3,2)")
    Yp: Dict[Tuple[int,int], np.ndarray] = {}
    for theta in range(3):
        q_dy, q_dx = q_pix_per_dir[theta]
        Yp[(theta,0)]  = bands[(theta,0)]
        Yp[(theta,+1)] = fourier_shift_spectrum(bands[(theta,+1)], ( q_dy, q_dx))
        Yp[(theta,-1)] = fourier_shift_spectrum(bands[(theta,-1)], ( -q_dy, -q_dx))
    return Yp


def build_pair_list_phase(include_pm: bool = True) -> List[Pair]:
    """
    Pairs for phase-difference fitting:
      compare (+1) vs (0), and (−1) vs (0). Optionally (+1) vs (−1).
    This yields phase = arg H(u±q) − arg H(u).
    """
    P: List[Pair] = []
    for theta in range(3):
        P.append(((theta,+1),(theta,0)))
        P.append(((theta,-1),(theta,0)))
        if include_pm:
            P.append(((theta,+1),(theta,-1)))
    return P
