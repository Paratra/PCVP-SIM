"""Exhaustive intermediate-quantity visualisation for the PCVP pipeline.

Re-runs PCVP's internal pipeline on a saved stack (default:
``runs/scout_re1.95_dBW34_perdir/stack_noisy.tif``) for a single SIM
direction, then writes one PNG per intermediate array so each step of
the estimator can be inspected (and used in a paper).

Outputs go into a fresh subfolder of ``figures/`` (default name:
``pcvp_intermediates_theta<N>``).  Each PNG is a single matplotlib
figure with a consistent style — the q-space coordinate convention
matches the rest of the project's figures (DC at the centre, axes in
pixels from DC).  Every q-space map carries:

  * GT marker (cyan diamond, "GT")          — manifest's q_true[theta]
  * q_est marker (magenta X, "q_est")       — PCVP's final estimate

A ``qc_summary.json`` is written alongside the PNGs, recording every
scalar QC field that PCVP normally returns (alpha_±, mismatch_ratio,
score, vp_sse, hessian_negdef, ...).

Coverage
--------

  Raw inputs (3 PNGs)
    01_raw_phase0..2.png            real-space raw SIM frames for theta

  Demodulated bands (6 PNGs, 3 × complex → mag + phase)
    10_band_B0_mag.png  / 11_band_B0_phase.png    baseband
    12_band_Bp_mag.png  / 13_band_Bp_phase.png    +sideband
    14_band_Bm_mag.png  / 15_band_Bm_phase.png    −sideband

  System (2 PNGs)
    20_otf_mag.png                  detection OTF |H(q)|
    21_pupil_mag.png                back-propagated coherent pupil

  Masks (2 PNGs)
    30_mask_otf.png                 |H| > 5% of peak
    31_base_mask.png                circle ∩ mask_otf (search domain)

  Wiener-equalised object proxies (6 PNGs, log mag + phase)
    40_U_mag.png  / 41_U_phase.png         U = B0·H*/(|H|²+λ)
    42_Vp_mag.png / 43_Vp_phase.png
    44_Vm_mag.png / 45_Vm_phase.png

  Weighting (1 PNG)
    50_weights_v3.png               w(q) for the search

  Correlation maps (8 PNGs)
    60_uv_p_mag.png / 61_uv_p_phase.png    + sideband complex correlation
    62_uv_m_mag.png / 63_uv_m_phase.png    − sideband
    64_uu_p.png  /  65_vv_p.png             normalisation pieces (+)
    66_uu_m.png  /  67_vv_m.png             normalisation pieces (−)
    68_n_p_map.png                          overlap pixel count

  Coherences / score (4 PNGs)
    70_rho_p.png                    ρ_+(q)
    71_rho_m.png                    ρ_−(−q) (after _negq_map)
    72_score_free.png               S(q) = ρ_+² + ρ_−²
    73_score_free_log.png           log10(S) for low-value detail

  Legal domain & ranking (3 PNGs)
    80_legal_mask.png               overlap + radial constraint
    81_zscore.png                   robust z(S) over legal domain
    82_topk_candidates.png          top-K peaks overlaid on z map

  Final estimate (1 PNG)
    90_final_qest_overlay.png       q_est + GT overlay on S

Plus the scalar JSON:
    qc_summary.json

Usage
-----

    python scripts/plot_pcvp_intermediates.py
        # default: runs/scout_re1.95_dBW34_perdir, theta=0
        # output:  figures/pcvp_intermediates_theta0/

    python scripts/plot_pcvp_intermediates.py --theta 1
    python scripts/plot_pcvp_intermediates.py --tif <path>.tif --manifest <path>.json
    python scripts/plot_pcvp_intermediates.py --out-dir figures/pcvp_paper_panels
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Tuple

import numpy as np
import tifffile
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack
from vpsim.fft_utils import build_pupil, otf_from_pupil
from vpsim.recon import demodulate_three_phase_single_dir
from vpsim.vp_estimator import (
    _cached_shift_basis,
    _circle_mask, _eval_objective_for_q,
    _inner_frac_from_otf_ratio, _mask_radius_px,
    _negq_map, _weights_v3,
)
from vpsim.vp_estimator_ev import (
    _fast_maps_components_v3, _legal_q_mask, _robust_zscore_map,
    _score_free, _topk_local_maxima,
)
from baselines import run_baseline
import tifffile as _tif


# ============================================================================
# Style — same conventions as plot_score_maps_3d.py
# ============================================================================

DEFAULT_TIF      = os.path.join(_ROOT, "runs", "demo_re1.50_dBW10_seed0_n256",
                                "stack_noisy.tif")
DEFAULT_MANIFEST = os.path.join(_ROOT, "runs", "demo_re1.50_dBW10_seed0_n256",
                                "manifest.json")

CMAP_LINEAR    = "turbo"     # default sequential cmap
CMAP_PHASE     = "twilight"   # cyclic for phase maps
CMAP_BOOL      = "gray"
GT_COLOR       = "#00BFFF"    # cyan diamond
PEAK_COLOR     = "#FF1493"    # magenta X
MARKER_GT_SIZE = 140
MARKER_PK_SIZE = 180

_MPL_RC = {
    "font.family":       "DejaVu Sans",
    "font.size":         13,
    "font.weight":       "bold",
    "axes.labelsize":    14,
    "axes.labelweight":  "bold",
    "axes.titlesize":    14,
    "axes.titleweight":  "bold",
    "xtick.labelsize":   12,
    "ytick.labelsize":   12,
    "legend.fontsize":   12,
    "axes.linewidth":    1.2,
    "axes.edgecolor":    "#000000",
    "figure.dpi":        120,
}


# ============================================================================
# Plotting helpers
# ============================================================================

def _axes_q(H: int, W: int) -> Tuple[np.ndarray, np.ndarray, tuple]:
    qy = np.arange(H) - H // 2
    qx = np.arange(W) - W // 2
    return qy, qx, (qx[0], qx[-1], qy[0], qy[-1])


def _save_heatmap(
    M: np.ndarray, out_path: str, *,
    title: str = "",
    cmap: str = CMAP_LINEAR,
    vmin: float | None = None, vmax: float | None = None,
    cbar_label: str = "",
    real_space: bool = False,           # if True, axes are pixel index (not q)
    log_scale: bool = False,
) -> None:
    """Render a single 2D map as a square PNG with consistent style.

    No GT / q_est markers — this script is intended for *intermediate
    quantity* inspection and the user requested a clean view.
    """
    M = np.asarray(M)
    if log_scale:
        finite = np.where(np.isfinite(M) & (M > 0), M, np.nan)
        floor = np.nanmin(finite) if np.isfinite(np.nanmin(finite)) else 1e-12
        M_disp = np.log10(np.where(np.isfinite(M) & (M > 0),
                                   M, max(floor * 1e-3, 1e-30)))
    else:
        M_disp = M

    H, W = M_disp.shape[-2], M_disp.shape[-1]
    if real_space:
        extent = (-0.5, W - 0.5, -0.5, H - 0.5)
        xlabel, ylabel = "x  [pixels]", "y  [pixels]"
    else:
        _qy, _qx, extent = _axes_q(H, W)
        xlabel, ylabel = "q_x  [pixels]", "q_y  [pixels]"

    plt.rcParams.update(_MPL_RC)
    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    im = ax.imshow(M_disp, origin="lower", extent=extent, cmap=cmap,
                   vmin=vmin, vmax=vmax, aspect="equal",
                   interpolation="nearest")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.tick_params(direction="in", top=True, right=True, width=1.2, length=4)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if cbar_label:
        cb.set_label(cbar_label)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.basename(out_path)}")


def _save_candidates_overlay(
    Z: np.ndarray, cands: list, out_path: str,
) -> None:
    """Z-score map with top-K candidate rings + rank numbers overlaid.

    No GT / q_est markers; only the algorithm-internal candidate ranking.
    """
    H, W = Z.shape
    _qy, _qx, extent = _axes_q(H, W)
    Z_disp = np.where(np.isfinite(Z), Z, np.nan)

    plt.rcParams.update(_MPL_RC)
    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    finite = Z_disp[np.isfinite(Z_disp)]
    vmin = float(np.nanpercentile(finite, 1)) if finite.size > 0 else 0
    vmax = float(np.nanpercentile(finite, 99)) if finite.size > 0 else 1
    im = ax.imshow(Z_disp, origin="lower", extent=extent,
                   cmap=CMAP_LINEAR, vmin=vmin, vmax=vmax,
                   aspect="equal", interpolation="nearest")
    for rank, c in enumerate(cands):
        dy = float(c["dy"]); dx = float(c["dx"])
        ax.scatter([dx], [dy], marker="o",
                   s=110, facecolor="none", edgecolor="#FFD700",
                   linewidth=2.0, zorder=4)
        ax.text(dx + 3, dy + 3, f"{rank+1}", color="#FFD700",
                fontsize=11, fontweight="bold", zorder=5)
    ax.set_xlabel("q_x  [pixels]"); ax.set_ylabel("q_y  [pixels]")
    ax.tick_params(direction="in", top=True, right=True, width=1.2, length=4)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("robust z-score")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.basename(out_path)}")


# ============================================================================
# PCVP pipeline (mirrors estimate_q_vp_ev_single_dir, exposing each step)
# ============================================================================

def _build_otf(meta_raw: dict) -> np.ndarray:
    P, _, _, _ = build_pupil(
        H=int(meta_raw["H"]), W=int(meta_raw["W"]),
        dx=float(meta_raw["dx_m"]), NA_det=float(meta_raw["NA_det"]),
        lambda_em=float(meta_raw["lambda_em_m"]),
        zernike_coeffs={},
    )
    OTF, _ = otf_from_pupil(P)
    return OTF, P


def _make_meta_for_run_baseline(meta_raw: dict) -> dict:
    return {
        "H":         int(meta_raw["H"]),
        "W":         int(meta_raw["W"]),
        "dx":        float(meta_raw["dx_m"]),
        "lambda_em": float(meta_raw["lambda_em_m"]),
        "lambda_ex": float(meta_raw["lambda_ex_m"]),
        "NA_det":    float(meta_raw["NA_det"]),
        "NA_illum":  float(meta_raw["NA_illum"]),
        "eta":       float(meta_raw.get("eta",
                                        float(meta_raw["re_factor"]) - 1.0)),
        "n_angles":  3, "n_phases":  3,
        "k_illum_cpm": float(meta_raw["k_illum_cpm"]),
        "thetas_rad":  list(meta_raw["thetas_rad"]),
        "phase_offset_per_dir_rad": meta_raw.get(
            "phase_offset_per_dir_rad", [0.0, 0.0, 0.0]),
    }


def run_pcvp_intermediate(
    stack: np.ndarray, OTF: np.ndarray, theta: int,
    *,
    otf_amp_thresh: float = 0.05,
    circle_frac: float = 0.98,
    center_mask_ratio_otf: float = 0.10,
    wiener_rel: float = 1e-2,
    min_overlap_frac: float = 0.20,
    h_weight_power: float = 1.0,
    top_k: int = 10,
    exclusion_radius: int = 5,
) -> dict:
    """Re-run the PCVP candidate-generation stage and return every
    intermediate quantity as a dict.  This is the same setup as
    :func:`vpsim.vp_estimator_ev.estimate_q_vp_ev_single_dir` in
    ``free_coherence`` mode (which is what ``_baseline_vp_ev_free`` uses).
    """
    raw_3p = stack[theta * 3:(theta + 1) * 3]
    B0, Bp, Bm = demodulate_three_phase_single_dir(raw_3p)

    Habs = np.abs(OTF)
    Hmax = float(np.max(Habs)) + 1e-30
    mask_otf = Habs > (otf_amp_thresh * Hmax)
    otf_radius_px = _mask_radius_px(mask_otf)
    inner_frac_otf = _inner_frac_from_otf_ratio(
        shape=B0.shape, circle_frac=circle_frac,
        otf_radius_px=float(otf_radius_px),
        center_mask_ratio_otf=center_mask_ratio_otf,
    )
    inner_frac_eff = float(max(0.0, inner_frac_otf))
    base_mask = (_circle_mask(B0.shape, frac=circle_frac,
                              inner_frac=inner_frac_eff) & mask_otf)

    Habs2 = (Habs ** 2).astype(np.float64)
    lam_reg = float(max(0.0, wiener_rel) * float(np.max(Habs2)))
    denom = Habs2 + lam_reg + 1e-30
    Hconj = np.conj(OTF)

    U  = np.zeros_like(B0)
    Vp = np.zeros_like(Bp)
    Vm = np.zeros_like(Bm)
    U [mask_otf] = (B0[mask_otf] * Hconj[mask_otf]) / denom[mask_otf]
    Vp[mask_otf] = (Bp[mask_otf] * Hconj[mask_otf]) / denom[mask_otf]
    Vm[mask_otf] = (Bm[mask_otf] * Hconj[mask_otf]) / denom[mask_otf]

    w_g = _weights_v3(
        shape=B0.shape, base_mask=base_mask, H=OTF,
        lam_reg=lam_reg, beta_high=0.0,
        h_weight_power=h_weight_power, circle_frac=circle_frac,
    )

    uv_p, uu_p, vv_p, n_p_map = _fast_maps_components_v3(
        U, Vp, base_mask, mask_otf, w_g)
    uv_m, uu_m, vv_m, n_m_map = _fast_maps_components_v3(
        U, Vm, base_mask, mask_otf, w_g)
    uv_m_neg = _negq_map(uv_m)
    uu_m_neg = _negq_map(uu_m)
    vv_m_neg = _negq_map(vv_m)
    n_neg_map = _negq_map(n_m_map)

    eps = 1e-12
    den_p = np.sqrt((uu_p + eps) * (vv_p + eps))
    den_m = np.sqrt((uu_m_neg + eps) * (vv_m_neg + eps))
    rho_p = np.where(den_p > 0, np.abs(uv_p) / den_p, 0.0)
    rho_m = np.where(den_m > 0, np.abs(uv_m_neg) / den_m, 0.0)
    rho_p = np.where(np.isfinite(rho_p), rho_p, 0.0)
    rho_m = np.where(np.isfinite(rho_m), rho_m, 0.0)
    score = _score_free(uv_p, uu_p, vv_p, uv_m_neg, uu_m_neg, vv_m_neg)

    min_overlap = float(max(
        64, round(min_overlap_frac * float(np.count_nonzero(base_mask)))))
    legal = _legal_q_mask(
        shape=B0.shape, n_map=n_p_map, n_neg=n_neg_map,
        min_overlap=min_overlap, q_min=4.0, q_max=None,
    )
    score_legal = np.where(legal, score, -np.inf)
    zmap, med, mad = _robust_zscore_map(score, legal)
    cands = _topk_local_maxima(
        zmap, legal, k=int(top_k),
        exclusion_radius=int(exclusion_radius))

    return dict(
        raw_3p=raw_3p,
        B0=B0, Bp=Bp, Bm=Bm,
        OTF=OTF, Habs=Habs,
        mask_otf=mask_otf, base_mask=base_mask,
        U=U, Vp=Vp, Vm=Vm,
        w_g=w_g, lam_reg=lam_reg,
        uv_p=uv_p, uu_p=uu_p, vv_p=vv_p, n_p_map=n_p_map,
        uv_m=uv_m, uu_m=uu_m, vv_m=vv_m, n_m_map=n_m_map,
        uv_m_neg=uv_m_neg, uu_m_neg=uu_m_neg, vv_m_neg=vv_m_neg,
        n_neg_map=n_neg_map,
        rho_p=rho_p, rho_m=rho_m,
        score=score, score_legal=score_legal,
        legal=legal,
        zmap=zmap, zmap_med=med, zmap_mad=mad,
        candidates=cands,
        min_overlap=min_overlap,
    )


# ============================================================================
# Step 4 — Subpixel refinement trace (mirrors _subpixel_refine_with_hessian)
# ============================================================================

def trace_subpixel_refine(
    U: np.ndarray, Vp: np.ndarray, Vm: np.ndarray,
    base_mask: np.ndarray, weights: np.ndarray,
    q_init: Tuple[float, float],
    *,
    iters: int = 3, h0: float = 1.0,
    hessian_tol: float = 1e-8,
    max_step_factor: float = 0.75,
) -> dict:
    """Replicates :func:`vpsim.vp_estimator_ev._subpixel_refine_with_hessian`
    in ``free_coherence`` mode, but **logs** every per-iteration quantity:

      ``samples``   — list of (qy, qx, score) for the 9 stencil points
      ``Hmat``      — 2×2 Hessian fitted to those 9 points
      ``eigvals``   — eigenvalues (negative-definite ⇒ both <  −ε)
      ``delta_raw`` — unconstrained Newton step  −H^{-1} g
      ``delta``     — trust-region clipped step (‖δ‖ ≤ 0.75 h)
      ``accepted``  — True if Hessian gate passed
      ``q_before``  — q at the start of this iteration
      ``q_after``   — q at the end of this iteration
      ``h``         — sampling radius for this iteration
    """
    from vpsim.vp_estimator import _eval_objective_for_q

    # Precompute the spatial-domain V's + shift basis (the fast path of
    # _eval_objective_for_q uses them to avoid redundant FFTs).
    from vpsim.fft_utils import ifft2c as _ifft2c
    Vp_spatial = _ifft2c(Vp)
    Vm_spatial = _ifft2c(Vm)
    shift_basis = _cached_shift_basis(U.shape)
    u_nonzero_mask = np.abs(U) > 0

    def f_at(qy: float, qx: float) -> float:
        s, *_ = _eval_objective_for_q(
            U=U, Vp=Vp, Vm=Vm,
            base_mask=base_mask, weights_base=weights,
            q_dy=float(qy), q_dx=float(qx),
            Vp_spatial=Vp_spatial, Vm_spatial=Vm_spatial,
            shift_basis=shift_basis, u_nonzero_mask=u_nonzero_mask,
        )
        return float(s) if np.isfinite(s) else -1e18

    qy, qx = float(q_init[0]), float(q_init[1])
    h = float(h0)
    best_qy, best_qx = qy, qx
    best_f = float("-inf")
    trace: list = []

    for it in range(int(iters)):
        offsets = [
            (0.0, 0.0),
            (+h, 0.0), (-h, 0.0), (0.0, +h), (0.0, -h),
            (+h, +h), (+h, -h), (-h, +h), (-h, -h),
        ]
        samples = []
        fvals = []
        for dy, dx in offsets:
            v = f_at(qy + dy, qx + dx)
            samples.append((qy + dy, qx + dx, v))
            fvals.append(float(v) if np.isfinite(v) else -1e18)

        imax = int(np.argmax(fvals))
        if fvals[imax] > best_f:
            best_f = float(fvals[imax])
            best_qy = qy + float(offsets[imax][0])
            best_qx = qx + float(offsets[imax][1])

        # Quadratic LSQ fit
        A = np.zeros((len(offsets), 6), dtype=np.float64)
        for i, (x, y) in enumerate(offsets):
            A[i, :] = [x * x, y * y, x * y, x, y, 1.0]
        bvec = np.asarray(fvals, dtype=np.float64)
        try:
            coef, *_ = np.linalg.lstsq(A, bvec, rcond=None)
            a, bq, c, d, e, _f0 = [float(v) for v in coef]
            Hmat = np.array([[2.0 * a, c], [c, 2.0 * bq]], dtype=np.float64)
            g = np.array([d, e], dtype=np.float64)
            eigvals = np.linalg.eigvalsh(Hmat).tolist()
            is_neg_def = bool(all(v < -float(hessian_tol) for v in eigvals))
            cond_num = float(np.linalg.cond(Hmat))
            if is_neg_def and cond_num < 1e8:
                delta_raw = -np.linalg.solve(Hmat, g)
                norm = float(np.linalg.norm(delta_raw))
                step_cap = float(max_step_factor) * h
                if norm > step_cap and norm > 0.0:
                    delta = delta_raw * (step_cap / norm)
                else:
                    delta = delta_raw.copy()
                q_before = (qy, qx)
                qy = qy + float(delta[0])
                qx = qx + float(delta[1])
                accepted = True
            else:
                delta_raw = np.zeros(2)
                delta = np.zeros(2)
                q_before = (qy, qx)
                qy, qx = best_qy, best_qx
                accepted = False
        except Exception:
            delta_raw = np.zeros(2); delta = np.zeros(2)
            Hmat = np.zeros((2, 2)); eigvals = [0.0, 0.0]
            q_before = (qy, qx); qy, qx = best_qy, best_qx
            accepted = False
            cond_num = float("inf")
            is_neg_def = False

        trace.append({
            "iter":       int(it),
            "h":          float(h),
            "samples":    [(float(s[0]), float(s[1]), float(s[2]))
                           for s in samples],
            "Hmat":       Hmat.tolist(),
            "eigvals":    [float(v) for v in eigvals],
            "is_neg_def": bool(is_neg_def),
            "cond_num":   float(cond_num),
            "delta_raw":  [float(delta_raw[0]), float(delta_raw[1])],
            "delta":      [float(delta[0]),     float(delta[1])],
            "accepted":   bool(accepted),
            "q_before":   (float(q_before[0]), float(q_before[1])),
            "q_after":    (float(qy), float(qx)),
        })
        h *= 0.5

    return {"trace": trace, "q_final": (float(qy), float(qx)),
            "q_init":  (float(q_init[0]), float(q_init[1])),
            "best_sampled": (float(best_qy), float(best_qx)),
            "best_score":   float(best_f)}


def _save_subpixel_trace_plot(
    S: np.ndarray, trace_info: dict, out_path: str,
    *, zoom_px: float = 2.0,
) -> None:
    """Plot subpixel refinement: zoomed S surface with 9-point stencils
    per iteration + Newton steps + final position.

    Stencils are colour-coded by iteration (cool→warm); accepted Newton
    steps are arrows from ``q_before`` to ``q_after``; rejected
    iterations (Hessian gate failed) are marked with a red 'x' on the
    stencil centre.
    """
    qf = trace_info["q_final"]; q0 = trace_info["q_init"]
    cy, cx = S.shape[0] // 2, S.shape[1] // 2

    # Window centred on q_init, ±(zoom_px + h0) pixels
    half = max(float(zoom_px), float(trace_info["trace"][0]["h"]) + 0.5)
    y0 = int(round(cy + q0[0] - half))
    y1 = int(round(cy + q0[0] + half)) + 1
    x0 = int(round(cx + q0[1] - half))
    x1 = int(round(cx + q0[1] + half)) + 1
    S_zoom = S[y0:y1, x0:x1]

    extent = (x0 - cx - 0.5, x1 - cx - 0.5,
              y0 - cy - 0.5, y1 - cy - 0.5)

    plt.rcParams.update(_MPL_RC)
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    im = ax.imshow(S_zoom, origin="lower", extent=extent, cmap=CMAP_LINEAR,
                   aspect="equal", interpolation="bilinear")

    # Stencils + arrows
    iter_cmap = plt.get_cmap("cool")
    n_iter = max(1, len(trace_info["trace"]))
    for k, step in enumerate(trace_info["trace"]):
        col = iter_cmap(k / max(n_iter - 1, 1))
        # 9 sample points (centre + 8 around)
        for (sqy, sqx, _v) in step["samples"]:
            ax.scatter([sqx], [sqy],
                       marker="o", s=70, facecolor="none",
                       edgecolor=col, linewidth=1.5, zorder=4)
        # Newton arrow (accepted) or rejection mark
        if step["accepted"]:
            qb = step["q_before"]; qa = step["q_after"]
            ax.annotate(
                "", xy=(qa[1], qa[0]), xytext=(qb[1], qb[0]),
                arrowprops=dict(arrowstyle="->", color=col, lw=2.4),
                zorder=6,
            )
        else:
            qb = step["q_before"]
            ax.scatter([qb[1]], [qb[0]], marker="x",
                       s=120, color="red", linewidth=2.5, zorder=6)
        # iteration index label
        ax.text(
            step["samples"][1][1], step["samples"][1][0],
            f" iter {k+1}\n h={step['h']:.2f}",
            color=col, fontsize=10, fontweight="bold",
            ha="left", va="center", zorder=7,
        )

    # Initial integer seed and final estimate
    ax.scatter([q0[1]], [q0[0]], marker="s", s=130,
               facecolor="white", edgecolor="black",
               linewidth=2.0, zorder=8, label=r"$q^{(0)}$")
    ax.scatter([qf[1]], [qf[0]], marker="*", s=300,
               facecolor="#FFD700", edgecolor="black",
               linewidth=1.6, zorder=9, label=r"$q^\dagger$")

    ax.set_xlabel("q_x  [pixels]"); ax.set_ylabel("q_y  [pixels]")
    ax.tick_params(direction="in", top=True, right=True, width=1.2, length=4)
    ax.set_title("Subpixel refinement trace  (Step 4)", loc="left", fontsize=11)
    ax.legend(loc="upper right", framealpha=0.92)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("S(q)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.basename(out_path)}")


# ============================================================================
# Demo-stack simulation (for --simulate)
# ============================================================================

_DEMO_BASE_PARAMS = dict(
    dx=135e-9,
    lambda_ex=525e-9, lambda_em=525e-9,
    NA_illum=0.8, NA_det=0.8,
    n_angles=3, n_phases=3,
    Iph=5000.0, contrast=0.9,
    phantom="microtubules",
    add_poisson=False, background=0.0,
)
_DEMO_PEAK_NORM = 255.0


def simulate_demo_stack(
    re: float, dbw: float, seed: int, size: int,
    out_dir: str,
) -> Tuple[str, str]:
    """Generate a fresh (stack_noisy.tif, manifest.json) pair at the
    given RE / dBW / seed / size; write both to ``out_dir``.  Returns
    the two paths."""
    os.makedirs(out_dir, exist_ok=True)
    eta = float(re) - 1.0
    p = SimParams(**{**_DEMO_BASE_PARAMS, "H": int(size), "W": int(size),
                     "obj_seed": int(seed), "eta": eta})
    stack_clean, meta, *_ = simulate_stack(p)
    peak = float(np.max(np.abs(stack_clean)))
    stack_scaled = stack_clean * (_DEMO_PEAK_NORM / max(peak, 1e-30))
    rng = np.random.default_rng(int(seed) * 1000 + int(dbw))
    sigma = 10.0 ** (float(dbw) / 20.0)
    noise = rng.normal(0.0, sigma, size=stack_scaled.shape).astype(np.float64)
    stack_noisy = stack_scaled + noise

    Hm = int(meta["H"]); Wm = int(meta["W"])
    dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    q_true = np.stack([k * np.sin(th) * Hm * dx,
                       k * np.cos(th) * Wm * dx], axis=-1)

    tif_path = os.path.join(out_dir, "stack_noisy.tif")
    manifest_path = os.path.join(out_dir, "manifest.json")
    _tif.imwrite(tif_path, stack_noisy.astype(np.float32),
                 photometric="minisblack")
    manifest = {
        "re_factor":   float(re),
        "eta":         float(eta),
        "noise_dBW":   float(dbw),
        "obj_seed":    int(seed),
        "H":           int(size), "W": int(size),
        "dx_m":        float(meta["dx"]),
        "lambda_em_m": float(meta["lambda_em"]),
        "lambda_ex_m": float(meta["lambda_ex"]),
        "NA_det":      float(meta["NA_det"]),
        "NA_illum":    float(meta["NA_illum"]),
        "contrast":    float(meta.get("contrast", 0.9)),
        "k_illum_cpm": float(meta["k_illum_cpm"]),
        "fc_incoh_cpm": float(meta.get("fc_incoh", 0.0)),
        "thetas_rad":  list(meta["thetas_rad"]),
        "q_true":      q_true.tolist(),
        "q_true_radius_pix": float(np.linalg.norm(q_true, axis=-1).mean()),
        "phase_offset_per_dir_rad": list(meta.get(
            "phase_offset_per_dir_rad", [0.0, 0.0, 0.0])),
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[sim ] wrote {tif_path}")
    print(f"[sim ] wrote {manifest_path}")
    return tif_path, manifest_path


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--tif", default=DEFAULT_TIF)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--theta", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--out-dir", default=None,
                    help="Output folder.  Default: "
                         "figures/pcvp_intermediates_<tag>_theta<N>")
    # --- demo-stack simulation (overrides --tif/--manifest) ---
    ap.add_argument("--simulate", action="store_true",
                    help="Generate a fresh stack at --re/--dbw/--seed/--size "
                         "instead of loading --tif/--manifest.")
    ap.add_argument("--re",   type=float, default=1.5,
                    help="Resolution-enhancement factor (eta = RE - 1).")
    ap.add_argument("--dbw",  type=float, default=10.0,
                    help="Gaussian noise power (dBW; sigma = 10^(dBW/20)).")
    ap.add_argument("--seed", type=int, default=0,
                    help="Object phantom seed.")
    ap.add_argument("--size", type=int, default=256,
                    help="Square stack side H = W.")
    args = ap.parse_args()

    # If --simulate, generate the demo stack and overwrite tif/manifest paths.
    sim_tag = ""
    if args.simulate:
        sim_dir = os.path.join(
            _ROOT, "runs",
            f"demo_re{args.re:.2f}_dBW{int(args.dbw)}_seed{args.seed}_n{args.size}",
        )
        print(f"[sim ] generating fresh stack at RE={args.re} dBW={args.dbw} "
              f"seed={args.seed} size={args.size} → {sim_dir}")
        args.tif, args.manifest = simulate_demo_stack(
            re=args.re, dbw=args.dbw, seed=args.seed, size=args.size,
            out_dir=sim_dir,
        )
        sim_tag = f"_re{args.re:.2f}_dBW{int(args.dbw)}_seed{args.seed}"

    out_dir = args.out_dir or os.path.join(
        _ROOT, "figures",
        f"pcvp_intermediates{sim_tag}_theta{args.theta}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[load] stack:    {args.tif}")
    print(f"[load] manifest: {args.manifest}")
    print(f"[load] out_dir:  {out_dir}")

    stack = np.asarray(tifffile.imread(args.tif), dtype=np.float64)
    with open(args.manifest) as f:
        meta_raw = json.load(f)

    theta = int(args.theta)
    gt_q = (float(meta_raw["q_true"][theta][0]),
            float(meta_raw["q_true"][theta][1]))
    print(f"[gt  ] theta={theta}  q_true = (qy={gt_q[0]:+.3f}, qx={gt_q[1]:+.3f}) px")

    OTF, P = _build_otf(meta_raw)
    meta = _make_meta_for_run_baseline(meta_raw)

    # ---- Run real PCVP to get the *final* q_est used for overlays --------
    print(f"[pcvp] running estimator on full stack ...")
    q_all = np.asarray(run_baseline("pcvp", stack, meta), dtype=np.float64)
    pk_q = (float(q_all[theta, 0]), float(q_all[theta, 1]))
    err = float(np.hypot(pk_q[0] - gt_q[0], pk_q[1] - gt_q[1]))
    print(f"[pcvp] q_est = (qy={pk_q[0]:+.3f}, qx={pk_q[1]:+.3f})  "
          f"err = {err:.3f} px")

    # ---- Reproduce intermediates for the chosen theta --------------------
    print(f"[pcvp] reproducing intermediates ...")
    I = run_pcvp_intermediate(stack, OTF, theta)

    # ===================================================================
    # Save every PNG
    # ===================================================================

    # --- 01-03 raw frames ---------------------------------------------
    for p in range(3):
        _save_heatmap(
            I["raw_3p"][p],
            os.path.join(out_dir, f"01_raw_phase{p}.png"),
            title=f"Raw frame  theta={theta}  phase={p}",
            cmap="gray", cbar_label="intensity",
            real_space=True,
        )

    # --- 10-15 bands ----------------------------------------------------
    for label, arr in [("B0", I["B0"]), ("Bp", I["Bp"]), ("Bm", I["Bm"])]:
        _save_heatmap(
            np.abs(arr),
            os.path.join(out_dir, f"1{['B0','Bp','Bm'].index(label)*2}_band_{label}_mag.png"),
            title=f"|{label}(q)|  (log)",
            cmap=CMAP_LINEAR, cbar_label="log10 |band|",
            log_scale=True,
        )
        _save_heatmap(
            np.angle(arr),
            os.path.join(out_dir,
                         f"1{['B0','Bp','Bm'].index(label)*2+1}_band_{label}_phase.png"),
            title=f"arg({label}(q))  [rad]",
            cmap=CMAP_PHASE, vmin=-np.pi, vmax=np.pi,
            cbar_label="phase [rad]",
        )

    # --- 20-21 system ---------------------------------------------------
    _save_heatmap(
        I["Habs"], os.path.join(out_dir, "20_otf_mag.png"),
        title="Detection OTF |H(q)|",
        cmap=CMAP_LINEAR, cbar_label="|H|",
    )
    _save_heatmap(
        np.abs(P), os.path.join(out_dir, "21_pupil_mag.png"),
        title="Pupil |P(q)|",
        cmap=CMAP_LINEAR, cbar_label="|P|",
    )

    # --- 30-31 masks ----------------------------------------------------
    _save_heatmap(
        I["mask_otf"].astype(np.float64),
        os.path.join(out_dir, "30_mask_otf.png"),
        title="mask_otf  (|H| > 0.05·max)",
        cmap=CMAP_BOOL, vmin=0, vmax=1, cbar_label="",
    )
    _save_heatmap(
        I["base_mask"].astype(np.float64),
        os.path.join(out_dir, "31_base_mask.png"),
        title="base_mask  (circle ∩ mask_otf)",
        cmap=CMAP_BOOL, vmin=0, vmax=1, cbar_label="",
    )

    # --- 40-45 Wiener-equalised proxies -------------------------------
    for i, (label, arr) in enumerate(
            [("U", I["U"]), ("Vp", I["Vp"]), ("Vm", I["Vm"])]):
        _save_heatmap(
            np.abs(arr),
            os.path.join(out_dir, f"4{i*2}_{label}_mag.png"),
            title=f"|{label}(q)|  Wiener-equalised  (log)",
            cmap=CMAP_LINEAR, cbar_label=f"log10 |{label}|",
            log_scale=True,
        )
        _save_heatmap(
            np.angle(arr),
            os.path.join(out_dir, f"4{i*2+1}_{label}_phase.png"),
            title=f"arg({label}(q))  [rad]",
            cmap=CMAP_PHASE, vmin=-np.pi, vmax=np.pi,
            cbar_label="phase [rad]",
        )

    # --- 50 weights ----------------------------------------------------
    _save_heatmap(
        I["w_g"], os.path.join(out_dir, "50_weights_v3.png"),
        title="weights  w(q)",
        cmap=CMAP_LINEAR, cbar_label="w",
    )

    # --- 60-68 correlation maps ---------------------------------------
    for i, (label, arr) in enumerate(
            [("uv_p", I["uv_p"]), ("uv_m", I["uv_m"])]):
        _save_heatmap(
            np.abs(arr),
            os.path.join(out_dir, f"6{i*2}_{label}_mag.png"),
            title=f"|{label}(q)|  (log)",
            cmap=CMAP_LINEAR, cbar_label=f"log10 |{label}|",
            log_scale=True,
        )
        _save_heatmap(
            np.angle(arr),
            os.path.join(out_dir, f"6{i*2+1}_{label}_phase.png"),
            title=f"arg({label}(q))  [rad]",
            cmap=CMAP_PHASE, vmin=-np.pi, vmax=np.pi,
            cbar_label="phase [rad]",
        )
    _save_heatmap(
        I["uu_p"], os.path.join(out_dir, "64_uu_p.png"),
        title="uu_p(q)",
        cmap=CMAP_LINEAR, cbar_label="uu_p", log_scale=True,
    )
    _save_heatmap(
        I["vv_p"], os.path.join(out_dir, "65_vv_p.png"),
        title="vv_p(q)",
        cmap=CMAP_LINEAR, cbar_label="vv_p", log_scale=True,
    )
    _save_heatmap(
        I["uu_m_neg"], os.path.join(out_dir, "66_uu_m_neg.png"),
        title="uu_m  (after _negq_map)",
        cmap=CMAP_LINEAR, cbar_label="uu_m_neg", log_scale=True,
    )
    _save_heatmap(
        I["vv_m_neg"], os.path.join(out_dir, "67_vv_m_neg.png"),
        title="vv_m  (after _negq_map)",
        cmap=CMAP_LINEAR, cbar_label="vv_m_neg", log_scale=True,
    )
    _save_heatmap(
        I["n_p_map"], os.path.join(out_dir, "68_n_p_map.png"),
        title="overlap  n_p(q)",
        cmap=CMAP_LINEAR, cbar_label="n_p (pixels)",
    )

    # --- 70-73 coherences + score -------------------------------------
    _save_heatmap(
        I["rho_p"], os.path.join(out_dir, "70_rho_p.png"),
        title="ρ_+(q)  normalised coherence",
        cmap=CMAP_LINEAR, vmin=0.0, vmax=1.0, cbar_label="ρ_+",
    )
    _save_heatmap(
        I["rho_m"], os.path.join(out_dir, "71_rho_m.png"),
        title="ρ_−(−q)  normalised coherence",
        cmap=CMAP_LINEAR, vmin=0.0, vmax=1.0, cbar_label="ρ_−",
    )
    _save_heatmap(
        I["score"], os.path.join(out_dir, "72_score_free.png"),
        title="S(q) = ρ_+² + ρ_−²  (linear)",
        cmap=CMAP_LINEAR, cbar_label="S",
    )
    _save_heatmap(
        I["score"], os.path.join(out_dir, "73_score_free_log.png"),
        title="S(q) = ρ_+² + ρ_−²  (log10)",
        cmap=CMAP_LINEAR, cbar_label="log10 S", log_scale=True,
    )

    # --- 80-82 legal domain & ranking ---------------------------------
    _save_heatmap(
        I["legal"].astype(np.float64),
        os.path.join(out_dir, "80_legal_mask.png"),
        title=f"legal_mask  (n_overlap ≥ {int(I['min_overlap'])})",
        cmap=CMAP_BOOL, vmin=0, vmax=1, cbar_label="",
    )
    # zmap has -inf outside legal — make a display version that maps -inf → NaN
    Zd = np.where(np.isfinite(I["zmap"]), I["zmap"], np.nan)
    _save_heatmap(
        Zd, os.path.join(out_dir, "81_zscore.png"),
        title=f"robust z-score  (median={I['zmap_med']:.3g}, "
              f"MAD={I['zmap_mad']:.3g})",
        cmap=CMAP_LINEAR, cbar_label="z-score",
    )
    _save_candidates_overlay(
        I["zmap"], I["candidates"],
        os.path.join(out_dir, "82_topk_candidates.png"),
    )

    # --- 90 final score map (no markers — pure surface) ----------------
    _save_heatmap(
        I["score"], os.path.join(out_dir, "90_final_S.png"),
        title=f"S(q) at the end of Step 2",
        cmap=CMAP_LINEAR, cbar_label="S",
    )

    # --- 91 Step 4: subpixel refinement trace -------------------------
    print(f"[pcvp] tracing subpixel refinement (Step 4) ...")
    # The integer seed used at runtime: argmax of legal+z-scored map.
    # For the trace we start at the highest-z candidate (i.e. top-K[0]).
    if I["candidates"]:
        q_seed = (float(I["candidates"][0]["dy"]),
                  float(I["candidates"][0]["dx"]))
    else:
        q_seed = (0.0, 0.0)
    # Reuse the same U/Vp/Vm/base_mask/weights produced in Step 1+2.
    # We re-run the inner setup to get them clean.
    I2 = run_pcvp_intermediate(stack, OTF, theta)
    # Build U/Vp/Vm/base_mask/w_g (already in I2)
    trace_info = trace_subpixel_refine(
        U=I2["U"], Vp=I2["Vp"], Vm=I2["Vm"],
        base_mask=I2["base_mask"], weights=I2["w_g"],
        q_init=q_seed,
    )
    _save_subpixel_trace_plot(
        S=I2["score"], trace_info=trace_info,
        out_path=os.path.join(out_dir, "91_subpixel_trace.png"),
    )

    # ---- QC scalar JSON ----------------------------------------------
    qc = {
        "theta":            int(theta),
        "gt_q_pix":         {"qy": gt_q[0], "qx": gt_q[1]},
        "pcvp_q_est_pix":   {"qy": pk_q[0], "qx": pk_q[1]},
        "err_pix":          float(err),
        "n_overlap_min":    float(I["min_overlap"]),
        "lam_reg":          float(I["lam_reg"]),
        "zmap_median":      float(I["zmap_med"]),
        "zmap_mad":         float(I["zmap_mad"]),
        "n_candidates":     int(len(I["candidates"])),
        "top_k_candidates": [
            {"rank": r, "dy": float(c["dy"]),
             "dx": float(c["dx"]), "z": float(c["z"])}
            for r, c in enumerate(I["candidates"])
        ],
    }
    qc_path = os.path.join(out_dir, "qc_summary.json")
    with open(qc_path, "w") as f:
        json.dump(qc, f, indent=2)
    print(f"\n[pcvp] wrote {qc_path}")
    print(f"[pcvp] all done — {len(os.listdir(out_dir))} files in {out_dir}")


if __name__ == "__main__":
    main()
