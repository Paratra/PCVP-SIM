"""Interactive 3D + 2D visualisation of each estimator's q-space score map.

For a single SIM direction, computes the surface that each of PCVP /
PCA-SIM / COR / FlexSIM internally searches when picking its peak, then
opens four browser windows (one per method) — each showing the surface
both as an interactive WebGL 3D plot and as a 2D heatmap side by side.
Both panels are annotated with:

  * the ground-truth wavevector from the manifest (green diamond, "GT")
  * each method's actual algorithm output via ``run_baseline`` (red X,
    "q_est") — i.e. where that estimator ends up after subpixel
    refinement, *not* simply the argmax of the displayed surface.

Plotly's WebGL backend rotates and pans far faster than matplotlib's
software-rendered 3D, even at 256x256 surfaces.

Each surface is linearly rescaled to ``[0, 1]`` over its own values —
the absolute scores across methods are not on a common scale by
construction (coherence vs spectrum magnitude vs ``|map|²``).

What each surface is
--------------------

  PCVP      free-coherence  ``S(q) = ρ_+²(q) + ρ_-²(q)``
            (see :func:`vpsim.vp_estimator_ev._score_free`).

  PCA-SIM   ``|B_+(q) · notch(q)|`` — first-sideband spectrum magnitude
            after a small DC notch (the integer-peak search space in
            ``baselines/matlab_ports.py:estimate_pca``).

  COR       ``|ifft2c(conj(B_0) · B_+ · w_OTF)|`` — OTF-weighted
            cross-correlation in shift space.

  FlexSIM   ``Jmap = mean(|map|²)`` ring-masked, where
            ``map = (corr + corrSymConj) · exp(-2πi·p/nbPh)`` (see
            ``EstimatePatterns.m:L89-99``).  The padded (1+over_fac)·H
            grid is centre-cropped back to ``H×W`` for visual
            comparability.

Usage
-----

    python scripts/plot_score_maps_3d.py
        # default: runs/resolution_sweep/re_2.0/stack_noisy.tif,
        # direction theta=0, OTF + GT pulled from sibling manifest.json.

    python scripts/plot_score_maps_3d.py --theta 1

    python scripts/plot_score_maps_3d.py --crop 120
        # zoom to q ∈ ±120 px (peak is near |q|≈105 at RE=2)

    python scripts/plot_score_maps_3d.py --no-show
        # write HTML files but do not auto-open the browser

    python scripts/plot_score_maps_3d.py --methods pcvp flexsim
        # only render selected methods

Output: ``figures/score_map_<method>_theta<N>.html`` — each one is a
standalone interactive HTML file.

Requires plotly (``pip install plotly``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from typing import Tuple

import numpy as np
import tifffile
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3D projection)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError as e:
    raise SystemExit(
        "plotly is required for this script. Install with: pip install plotly"
    ) from e

from vpsim.fft_utils import build_pupil, otf_from_pupil, fft2c, ifft2c
from vpsim.recon import demodulate_three_phase_single_dir
from vpsim.vp_estimator import (
    _circle_mask, _inner_frac_from_otf_ratio, _mask_radius_px,
    _negq_map, _weights_v3,
)
from vpsim.vp_estimator_ev import _fast_maps_components_v3, _legal_q_mask, _score_free
from baselines.flexsim import (
    _cross_corr, _generate_otf, _mask_ft, _remove_wf_and_mask,
)
from baselines import run_baseline


# ----------------------------------------------------------------------------
# Defaults — tweak the constants here for styling.
# ----------------------------------------------------------------------------

# DEFAULT_TIF      = os.path.join(_ROOT, "runs", "resolution_sweep", "re_2.0", "stack_noisy.tif")
# DEFAULT_MANIFEST = os.path.join(_ROOT, "runs", "resolution_sweep", "re_2.0", "manifest.json")
DEFAULT_TIF      = os.path.join(_ROOT, "runs", "scout_re1.95_dBW34_perdir",  "stack_noisy.tif")
DEFAULT_MANIFEST = os.path.join(_ROOT, "runs", "scout_re1.95_dBW34_perdir", "manifest.json")
DEFAULT_OUT_DIR  = os.path.join(_ROOT, "figures")

# Default colormap.  Override at runtime with ``--cmap <name>``.  Recommended
# names (all work for matplotlib *and* Plotly's go.Heatmap/go.Surface):
#   Plasma   — purple → pink → orange → yellow   (default)
#   Magma    — black-purple → pink → orange → white  (peak pops more)
#   Inferno  — black → red → yellow              (very contrasty, dramatic)
#   Viridis  — dark blue-purple → green → yellow (perceptually uniform)
#   Cividis  — dark blue → yellow                (colour-blind friendly)
#   Turbo    — blue → green → red                (rainbow-like, max contrast)
#   Hot      — black → red → yellow → white      (strong peak emphasis)
#   Spectral_r — blue → green → yellow → red     (sequential-ish from a diverging map)
CMAP_NAME           = "Turbo"
GT_COLOR            = "#00008B"   # ground truth marker (dark blue)
PEAK_COLOR          = "#FF1493"   # algorithm estimate marker (magenta X)
MARKER_SIZE_2D      = 14
MARKER_SIZE_3D      = 7
FIG_WIDTH           = 1300
FIG_HEIGHT          =  600

ALL_METHODS = ["pcvp", "pca", "cor", "flexsim"]

METHOD_TITLE = {
    "pcvp":    "PCVP — free-coherence S(q) = ρ²₊ + ρ²₋",
    "pca":     "PCA-SIM — |B₊(q) · notch(q)|",
    "cor":     "COR — |ifft₂c(conj(B₀)·B₊·w_OTF)|",
    "flexsim": "FlexSIM — mean(|map|²) ring-masked",
}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _normalise01(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=np.float64)
    M = np.where(np.isfinite(M), M, 0.0)
    m_min, m_max = float(M.min()), float(M.max())
    if m_max - m_min < 1e-30:
        return np.zeros_like(M)
    return (M - m_min) / (m_max - m_min)


def _crop_to(M: np.ndarray, half_extent: int) -> np.ndarray:
    H, W = M.shape
    cy, cx = H // 2, W // 2
    y0, y1 = max(cy - half_extent, 0), min(cy + half_extent + 1, H)
    x0, x1 = max(cx - half_extent, 0), min(cx + half_extent + 1, W)
    return M[y0:y1, x0:x1]


def _z_at_q(M: np.ndarray, q_yx: Tuple[float, float]) -> float:
    """Sample the (normalised) map at a centered (qy, qx) using nearest-pixel."""
    H, W = M.shape
    cy, cx = H // 2, W // 2
    iy = int(round(cy + float(q_yx[0])))
    ix = int(round(cx + float(q_yx[1])))
    if 0 <= iy < H and 0 <= ix < W:
        return float(M[iy, ix])
    return 0.0


# ----------------------------------------------------------------------------
# Score-map builders (one per method, theta-specific)
# ----------------------------------------------------------------------------

def build_pcvp_map(B0, Bp, Bm, OTF) -> np.ndarray:
    Habs = np.abs(OTF)
    Hmax = float(np.max(Habs)) + 1e-30
    mask_otf = Habs > (0.05 * Hmax)
    otf_radius_px = _mask_radius_px(mask_otf)
    inner_frac_otf = _inner_frac_from_otf_ratio(
        shape=B0.shape, circle_frac=0.98,
        otf_radius_px=float(otf_radius_px),
        center_mask_ratio_otf=0.10,
    )
    inner_frac_eff = float(max(0.0, inner_frac_otf))
    base_mask = _circle_mask(B0.shape, frac=0.98, inner_frac=inner_frac_eff) & mask_otf

    Habs2 = (Habs ** 2).astype(np.float64)
    lam_reg = float(max(0.0, 1e-2) * float(np.max(Habs2)))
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
        lam_reg=lam_reg, beta_high=0.0, h_weight_power=1.0,
        circle_frac=0.98,
    )
    uv_p, uu_p, vv_p, n_p_map = _fast_maps_components_v3(U, Vp, base_mask, mask_otf, w_g)
    uv_m, uu_m, vv_m, n_m_map = _fast_maps_components_v3(U, Vm, base_mask, mask_otf, w_g)
    uv_m_neg = _negq_map(uv_m)
    uu_m_neg = _negq_map(uu_m)
    vv_m_neg = _negq_map(vv_m)
    n_neg_map = _negq_map(n_m_map)
    S = _score_free(uv_p, uu_p, vv_p, uv_m_neg, uu_m_neg, vv_m_neg)

    # Mask the overlap-invalid region so the displayed surface matches the
    # domain PCVP actually argmaxes over.  Otherwise the four corners — where
    # ``n_overlap(q) → 0`` makes the normalised coherence ratio numerically
    # spurious — light up despite never being picked at runtime.
    # Uses the same 20% overlap threshold PCVP applies via ``_legal_q_mask``
    # (cf. ``estimate_q_vp_ev_single_dir`` and ``_baseline_vp_ev_free``).
    min_overlap = float(max(64, round(0.20 * float(np.count_nonzero(base_mask)))))
    legal = _legal_q_mask(
        shape=B0.shape, n_map=n_p_map, n_neg=n_neg_map,
        min_overlap=min_overlap,
        q_min=4.0, q_max=None,   # no narrow annular prior; just remove corners
    )
    S = np.where(legal, S, 0.0)
    return S


def _geometric_otf_disk(shape: Tuple[int, int], fc_incoh_pix: float,
                        margin_px: float = 2.0) -> np.ndarray:
    """Boolean disk of radius ``fc_incoh_pix + margin``.

    Mirrors how PCA / COR build their ``notch_filter`` in
    ``baselines/matlab_ports.py:_prepare_notch_filter`` — a hard geometric
    disk just outside the incoherent cutoff (rather than an amplitude
    threshold on ``|OTF|``, which under-includes the cutoff edge).
    """
    H, W = int(shape[0]), int(shape[1])
    cy, cx = H // 2, W // 2
    yy, xx = np.indices((H, W))
    rr = np.hypot(yy - cy, xx - cx)
    return rr <= (float(fc_incoh_pix) + float(margin_px))


def build_pca_map(Bp: np.ndarray, fc_incoh_pix: float,
                  notch_radius_px: int = 3) -> np.ndarray:
    H, W = Bp.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.indices((H, W))
    rr = np.hypot(yy - cy, xx - cx)
    # DC notch (soft) + geometric OTF disk (fc_incoh + 2 px margin) — matches
    # the actual ``notch_filter = notch0 * mask_2na`` in MATLAB ports.
    notch = np.ones((H, W), dtype=np.float64)
    notch[rr < notch_radius_px] = 0.0
    disk = _geometric_otf_disk(Bp.shape, fc_incoh_pix).astype(np.float64)
    return np.abs(Bp) * notch * disk


def build_cor_map(B0: np.ndarray, Bp: np.ndarray,
                  fc_incoh_pix: float) -> np.ndarray:
    # Same geometric OTF disk weighting as PCA, so q at the cutoff edge
    # (where GT sits at RE = 2) stays visible.
    w = _geometric_otf_disk(B0.shape, fc_incoh_pix).astype(np.float64)
    return np.abs(ifft2c(np.conj(B0) * Bp * w))


def build_flexsim_map(
    raw_3p: np.ndarray, dx_m: float, lambda_em_m: float, NA_det: float,
    n_phases: int = 3, ring_region: Tuple[float, float] = (0.0, 1.0),
    maskWF: float = 0.3,
) -> np.ndarray:
    H, W = raw_3p.shape[-2], raw_3p.shape[-1]
    res = 1.0
    lamb = float(lambda_em_m) / float(dx_m)
    y_arr = raw_3p.astype(np.float64, copy=False)
    y_min, y_max = float(y_arr.min()), float(y_arr.max())
    y_arr = (y_arr - y_min) / (y_max - y_min + 1e-30)
    wf = y_arr.mean(axis=0)
    FCut = 2.0 * float(NA_det) / lamb * res

    G, wf_out = _remove_wf_and_mask(y_arr, wf, NA_det, lamb, res, maskWF)
    map_, _, _ = _cross_corr(G, wf_out, res, n_phases, over_fac=2, eq_ph=True)
    abs2 = np.abs(map_) ** 2
    jmap_pos = _mask_ft(abs2.astype(np.float64), FCut, ring_region)

    Hp, Wp = jmap_pos.shape
    cy, cx = Hp // 2, Wp // 2
    return jmap_pos[cy - H // 2: cy + H // 2, cx - W // 2: cx + W // 2]


# ----------------------------------------------------------------------------
# Plotting (plotly: 1x2 panel per method, surface + heatmap)
# ----------------------------------------------------------------------------

def _plot_method_plotly(
    title: str,
    M: np.ndarray,
    gt_q: Tuple[float, float],         # (qy, qx)
    peak_q: Tuple[float, float],       # (qy, qx)
    out_html: str,
    crop: int | None = None,
    stride: int = 1,
    open_browser: bool = True,
) -> None:
    if crop is not None and crop > 0:
        M = _crop_to(M, crop)
    H, W = M.shape
    qy_axis = np.arange(H) - H // 2
    qx_axis = np.arange(W) - W // 2

    # Optional surface subsampling (heatmap stays full resolution).
    s = max(1, int(stride))
    M_3d = M[::s, ::s]
    qy_3d = qy_axis[::s]
    qx_3d = qx_axis[::s]

    gt_z   = _z_at_q(M, gt_q)
    peak_z = _z_at_q(M, peak_q)
    # Lift markers slightly above surface for legibility
    z_offset = 0.05

    fig = make_subplots(
        rows=1, cols=2,
        column_widths=[0.55, 0.45],
        specs=[[{"type": "surface"}, {"type": "heatmap"}]],
        subplot_titles=("3D surface (interactive)", "2D heatmap"),
        horizontal_spacing=0.08,
    )

    # ---- 3D surface (col 1) -------------------------------------------------
    fig.add_trace(
        go.Surface(
            x=qx_3d, y=qy_3d, z=M_3d,
            colorscale=CMAP_NAME,
            showscale=False,
            contours=dict(z=dict(show=False)),
            opacity=0.95,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[float(gt_q[1])], y=[float(gt_q[0])], z=[gt_z + z_offset],
            mode="markers+text",
            marker=dict(size=MARKER_SIZE_3D, color=GT_COLOR, symbol="diamond",
                        line=dict(color="#000", width=1)),
            text=["GT"], textposition="top center",
            name="GT", legendgroup="gt",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[float(peak_q[1])], y=[float(peak_q[0])], z=[peak_z + z_offset],
            mode="markers+text",
            marker=dict(size=MARKER_SIZE_3D, color=PEAK_COLOR, symbol="x",
                        line=dict(color="#000", width=1)),
            text=["q_est"], textposition="bottom center",
            name="q_est", legendgroup="qest",
        ),
        row=1, col=1,
    )

    # ---- 2D heatmap (col 2) ------------------------------------------------
    fig.add_trace(
        go.Heatmap(
            x=qx_axis, y=qy_axis, z=M,
            colorscale=CMAP_NAME, showscale=True,
            colorbar=dict(title="score", thickness=10, len=0.85, x=1.02),
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[float(gt_q[1])], y=[float(gt_q[0])],
            mode="markers+text",
            marker=dict(size=MARKER_SIZE_2D, color=GT_COLOR, symbol="diamond",
                        line=dict(color="#000", width=1)),
            text=["GT"], textposition="top center",
            name="GT", legendgroup="gt", showlegend=False,
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[float(peak_q[1])], y=[float(peak_q[0])],
            mode="markers+text",
            marker=dict(size=MARKER_SIZE_2D, color=PEAK_COLOR, symbol="x",
                        line=dict(color="#000", width=1)),
            text=["q_est"], textposition="bottom center",
            name="q_est", legendgroup="qest", showlegend=False,
        ),
        row=1, col=2,
    )

    err_pix = float(np.hypot(peak_q[0] - gt_q[0], peak_q[1] - gt_q[1]))
    fig.update_layout(
        title=f"{title}   ·   |q_est − GT| = {err_pix:.3f} px",
        width=FIG_WIDTH, height=FIG_HEIGHT,
        margin=dict(l=10, r=10, t=70, b=10),
        legend=dict(x=0.01, y=0.99),
    )
    fig.update_xaxes(title_text="q_x  [pixels]", row=1, col=2)
    fig.update_yaxes(title_text="q_y  [pixels]", row=1, col=2,
                     scaleanchor="x", scaleratio=1)
    fig.update_scenes(
        xaxis_title="q_x  [pixels]",
        yaxis_title="q_y  [pixels]",
        zaxis_title="score (norm.)",
        zaxis=dict(range=[0.0, 1.05]),
        aspectmode="cube",
        camera=dict(eye=dict(x=1.4, y=-1.4, z=1.0)),
        row=1, col=1,
    )

    os.makedirs(os.path.dirname(out_html) or ".", exist_ok=True)
    fig.write_html(out_html, include_plotlyjs="cdn", full_html=True)
    print(f"  wrote {out_html}")
    if open_browser:
        webbrowser.open("file://" + os.path.abspath(out_html))


# ----------------------------------------------------------------------------
# Static (matplotlib) figures — per-method 2D heatmap and 3D surface
# ----------------------------------------------------------------------------

# Bigger + bolder text everywhere so labels survive when the figure is
# shrunk into a paper column.  Tweak these to taste.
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

# 3D guide line — yellow dashed segment from the surface point up to the
# elevated marker, so markers don't get occluded by tall noise peaks.
GUIDE_COLOR     = "#FFD700"
GUIDE_LW        = 1.8
MARKER_Z_OFFSET = 1.25      # markers drawn at z = MARKER_Z_OFFSET (well above ceiling 1.0)
ZLIM_3D         = (0.0, 1.40)

# 3D camera defaults — flatter view (lower elev) makes the surface read more
# like a landscape and lets the markers above the data sit higher in the
# frame.  Matplotlib default is elev=30, azim=-60.  Override with
# ``--elev`` / ``--azim`` from the CLI.
VIEW_ELEV       = 15.0
VIEW_AZIM       = -60.0


CONTOUR_LEVELS = (0.5, 0.7, 0.85, 0.95)
CONTOUR_COLOR  = "#FFFFFF"
CONTOUR_LW     = 1.3


def _plot_static_2d(
    method: str, title: str, M: np.ndarray,
    gt_q: Tuple[float, float] | None, peak_q: Tuple[float, float],
    out_png: str, crop: int | None = None,
    show_legend: bool = False,
    show_colorbar: bool = False,
) -> None:
    if crop is not None and crop > 0:
        M = _crop_to(M, crop)
    H, W = M.shape
    qy = np.arange(H) - H // 2
    qx = np.arange(W) - W // 2
    extent = (qx[0], qx[-1], qy[0], qy[-1])

    plt.rcParams.update(_MPL_RC)
    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    im = ax.imshow(M, origin="lower", extent=extent, cmap=CMAP_NAME.lower(),
                   vmin=0.0, vmax=1.0, aspect="equal",
                   interpolation="nearest")
    # Hollow boxes (no fill) so the region under each marker stays visible.
    # The GT box is only drawn when a ground truth is supplied; pass gt_q=None
    # for real experimental data (no ground truth) so only q_est is marked.
    if gt_q is not None:
        ax.scatter([gt_q[1]], [gt_q[0]], marker="s", s=520,
                   facecolor="none", edgecolor=GT_COLOR, linewidth=3.0,
                   zorder=5, label="GT")
    ax.scatter([peak_q[1]], [peak_q[0]], marker="s", s=200,
               facecolor="none", edgecolor=PEAK_COLOR, linewidth=3.0,
               zorder=6, label="q_est")
    ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.tick_params(direction="in", top=True, right=True, width=1.2, length=4)
    if show_colorbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("score (norm.)")
    if show_legend:
        # Fixed-size proxy handles so the large data-marker sizes don't blow
        # up (and overlap) inside the legend box.
        handles = []
        if gt_q is not None:
            handles.append(plt.Line2D(
                [], [], marker="s", linestyle="none", markersize=12,
                markerfacecolor="none", markeredgecolor=GT_COLOR,
                markeredgewidth=2.5, label="GT"))
        handles.append(plt.Line2D(
            [], [], marker="s", linestyle="none", markersize=12,
            markerfacecolor="none", markeredgecolor=PEAK_COLOR,
            markeredgewidth=2.5, label="q_est"))
        ax.legend(handles=handles, loc="upper left",
                  framealpha=0.95, frameon=True,
                  labelspacing=1.0, handletextpad=0.8, borderpad=0.8)
    fig.tight_layout()
    fig.canvas.manager.set_window_title(f"2D · {method}")
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0)
    print(f"  wrote {out_png}")


def _plot_static_2d_zoom(
    method: str, title: str, M: np.ndarray,
    gt_q: Tuple[float, float] | None, peak_q: Tuple[float, float],
    out_png: str, win_px: int = 20,
    show_colorbar: bool = False,
    show_legend: bool = False,
) -> None:
    """N x N (default 20) zoom centered on q_est; only a red q_est dot."""
    H, W = M.shape
    cy, cx = H // 2, W // 2
    iy = int(round(cy + float(peak_q[0])))
    ix = int(round(cx + float(peak_q[1])))
    half = int(win_px) // 2
    y0, y1 = max(iy - half, 0), min(iy + half, H)
    x0, x1 = max(ix - half, 0), min(ix + half, W)
    # Snap to exactly win_px pixels per side when the window fits.
    if (y1 - y0) > int(win_px):
        y1 = y0 + int(win_px)
    if (x1 - x0) > int(win_px):
        x1 = x0 + int(win_px)
    M_zoom = M[y0:y1, x0:x1]

    qy_lo = y0 - cy - 0.5; qy_hi = y1 - cy - 0.5
    qx_lo = x0 - cx - 0.5; qx_hi = x1 - cx - 0.5
    extent = (qx_lo, qx_hi, qy_lo, qy_hi)
    qy = np.arange(y0, y1) - cy
    qx = np.arange(x0, x1) - cx
    QX, QY = np.meshgrid(qx, qy)

    plt.rcParams.update(_MPL_RC)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    im = ax.imshow(M_zoom, origin="lower", extent=extent,
                   cmap=CMAP_NAME.lower(), vmin=0.0, vmax=1.0,
                   aspect="equal", interpolation="nearest")

    # small red dot at q_est subpixel position
    ax.scatter([peak_q[1]], [peak_q[0]], marker="o", s=36,
               facecolor="#FF0000", edgecolor="#000000", linewidth=0.6,
               zorder=10, label="q_est")

    ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.tick_params(direction="in", top=True, right=True, width=1.2, length=4)
    if show_legend:
        qest_handle = plt.Line2D(
            [], [], marker="o", linestyle="none", markersize=8,
            markerfacecolor="#FF0000", markeredgecolor="#000000",
            markeredgewidth=0.6, label="q_est")
        ax.legend(handles=[qest_handle], loc="upper left",
                  framealpha=0.95, frameon=True, borderpad=0.6)
    if show_colorbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("score (norm.)")
    fig.tight_layout()
    fig.canvas.manager.set_window_title(f"2D zoom · {method}")
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0)
    print(f"  wrote {out_png}")


def _save_standalone_colorbar(
    out_png: str, *, cmap_name: str = CMAP_NAME,
    vmin: float = 0.0, vmax: float = 1.0, label: str = "score (norm.)",
) -> None:
    """Write the score colorbar as its own standalone PNG."""
    import matplotlib as mpl
    plt.rcParams.update(_MPL_RC)
    fig, ax = plt.subplots(figsize=(0.6, 5.0))
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    cb = mpl.colorbar.ColorbarBase(
        ax, cmap=plt.get_cmap(cmap_name.lower()), norm=norm,
        orientation="vertical")
    cb.set_label(label, fontsize=20, fontweight="bold")
    cb.ax.tick_params(direction="in", width=1.2, length=4, labelsize=18)
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"  wrote {out_png}")


def _plot_static_3d(
    method: str, title: str, M: np.ndarray,
    gt_q: Tuple[float, float] | None, peak_q: Tuple[float, float],
    out_png: str, crop: int | None = None,
    stride: int = 1,
    show_legend: bool = False,
) -> None:
    if crop is not None and crop > 0:
        M = _crop_to(M, crop)
    H, W = M.shape
    qy = np.arange(H) - H // 2
    qx = np.arange(W) - W // 2
    QX, QY = np.meshgrid(qx, qy)
    s = max(1, int(stride))

    peak_z = _z_at_q(M, peak_q)

    plt.rcParams.update(_MPL_RC)
    fig = plt.figure(figsize=(6.8, 5.8))
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=float(VIEW_ELEV), azim=float(VIEW_AZIM))
    ax.plot_surface(
        QX[::s, ::s], QY[::s, ::s], M[::s, ::s],
        cmap=CMAP_NAME.lower(), vmin=0.0, vmax=1.0,
        linewidth=0, antialiased=False, alpha=0.95,
    )

    # Lift markers to a fixed elevated z so they're never occluded by tall
    # noise peaks; draw yellow dashed guide lines from the surface up to
    # each marker so the link to the actual surface value stays clear.
    m_z = float(MARKER_Z_OFFSET)
    points = [(peak_q, peak_z)]
    if gt_q is not None:
        points.append((gt_q, _z_at_q(M, gt_q)))
    for q_yx, z_surf in points:
        ax.plot(
            [q_yx[1], q_yx[1]],
            [q_yx[0], q_yx[0]],
            [float(z_surf), m_z],
            linestyle="--", color=GUIDE_COLOR, linewidth=GUIDE_LW,
            zorder=8, alpha=0.95,
        )
    if gt_q is not None:
        ax.scatter([gt_q[1]], [gt_q[0]], [m_z],
                   marker="D", s=140, color=GT_COLOR,
                   edgecolor="#000000", linewidth=1.3,
                   depthshade=False, zorder=10, label="GT")
    ax.scatter([peak_q[1]], [peak_q[0]], [m_z],
               marker="X", s=180, color=PEAK_COLOR,
               edgecolor="#000000", linewidth=1.3,
               depthshade=False, zorder=11, label="q_est")

    ax.set_xlabel("q_x  [pixels]")
    ax.set_ylabel("q_y  [pixels]")
    ax.set_zlabel("score (norm.)")
    ax.set_zlim(*ZLIM_3D)
    if show_legend:
        ax.legend(loc="upper left", framealpha=0.95)
    fig.tight_layout()
    fig.canvas.manager.set_window_title(f"3D · {method}")
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"  wrote {out_png}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def _build_otf(meta: dict) -> np.ndarray:
    P, _, _, _ = build_pupil(
        H=int(meta["H"]), W=int(meta["W"]),
        dx=float(meta["dx_m"]), NA_det=float(meta["NA_det"]),
        lambda_em=float(meta["lambda_em_m"]),
        zernike_coeffs={},
    )
    OTF, _ = otf_from_pupil(P)
    return OTF


def _make_meta_for_run_baseline(meta: dict) -> dict:
    """Convert the resolution-sweep manifest into the schema ``run_baseline``
    expects (matches what ``run_noise_sweep.py`` passes through)."""
    return {
        "H":         int(meta["H"]),
        "W":         int(meta["W"]),
        "dx":        float(meta["dx_m"]),
        "lambda_em": float(meta["lambda_em_m"]),
        "lambda_ex": float(meta["lambda_ex_m"]),
        "NA_det":    float(meta["NA_det"]),
        "NA_illum":  float(meta["NA_illum"]),
        "eta":       float(meta.get("eta", float(meta["re_factor"]) - 1.0)),
        "n_angles":  3,
        "n_phases":  3,
        "k_illum_cpm": float(meta["k_illum_cpm"]),
        "thetas_rad":  list(meta["thetas_rad"]),
        "phase_offset_per_dir_rad": meta.get("phase_offset_per_dir_rad", [0.0, 0.0, 0.0]),
    }


def main() -> None:
    global CMAP_NAME, VIEW_ELEV, VIEW_AZIM
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tif", default=DEFAULT_TIF)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--theta", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--crop", type=int, default=None,
                    help="Zoom: crop both panels to q ∈ ±N pixels.")
    ap.add_argument("--stride", type=int, default=1,
                    help="3D surface subsampling stride (heatmap unaffected).")
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS,
                    choices=ALL_METHODS,
                    help="Subset of methods to render.")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--no-show", action="store_true",
                    help="Save PNGs without opening the matplotlib windows.")
    ap.add_argument("--no-static", action="store_true",
                    help="Skip writing static PNG figures (2D + 3D per method).")
    ap.add_argument("--html", action="store_true",
                    help="Also write per-method interactive Plotly HTML files "
                         "(off by default).")
    ap.add_argument("--legend-method", default="cor",
                    choices=ALL_METHODS,
                    help="Which method's panel gets the legend (default: cor).")
    ap.add_argument("--colorbar-method", default="pcvp",
                    choices=ALL_METHODS,
                    help="Which 2D panel gets the colorbar (default: pcvp).")
    ap.add_argument(
        "--cmap", default=CMAP_NAME,
        help=(
            "Colormap name (matplotlib + Plotly compatible).  Try:  "
            "Plasma | Magma | Inferno | Viridis | Cividis | Turbo | Hot | "
            "Spectral_r | hot_r | gist_heat | nipy_spectral .  "
            f"Default: {CMAP_NAME}."
        ),
    )
    ap.add_argument("--elev", type=float, default=VIEW_ELEV,
                    help=f"3D camera elevation angle (default: {VIEW_ELEV}).")
    ap.add_argument("--azim", type=float, default=VIEW_AZIM,
                    help=f"3D camera azimuth angle (default: {VIEW_AZIM}).")
    args = ap.parse_args()

    # Honour --cmap by rebinding the module-level constant the plotters use.
    CMAP_NAME = str(args.cmap)
    VIEW_ELEV = float(args.elev)
    VIEW_AZIM = float(args.azim)

    # ---- 1. Load -----------------------------------------------------------
    print(f"[load] stack: {args.tif}")
    stack = np.asarray(tifffile.imread(args.tif), dtype=np.float64)
    if stack.ndim != 3 or stack.shape[0] != 9:
        raise SystemExit(f"expected (9,H,W) stack, got {stack.shape}")
    with open(args.manifest) as f:
        meta_raw = json.load(f)
    print(f"[load] manifest: {args.manifest}")
    print(f"[load] H={meta_raw['H']}  dx={meta_raw['dx_m']*1e9:.1f} nm  "
          f"NA={meta_raw['NA_det']}  lambda_em={meta_raw['lambda_em_m']*1e9:.1f} nm")
    meta = _make_meta_for_run_baseline(meta_raw)

    theta = int(args.theta)
    gt_q = (float(meta_raw["q_true"][theta][0]),     # qy
            float(meta_raw["q_true"][theta][1]))     # qx
    print(f"[gt  ] theta={theta}  q_true = (qy={gt_q[0]:+.3f}, qx={gt_q[1]:+.3f}) px")

    # ---- 2. OTF + demod ----------------------------------------------------
    OTF = _build_otf(meta_raw)
    raw_3p = stack[theta * 3:(theta + 1) * 3]
    B0, Bp, Bm = demodulate_three_phase_single_dir(raw_3p)
    # Incoherent OTF cutoff in pixels (= 2·NA·H·dx for the project's centered
    # FFT convention).  Used to build the geometric disks for PCA / COR maps.
    fc_incoh_pix = (
        2.0 * float(meta_raw["NA_det"]) / float(meta_raw["lambda_em_m"])
        * float(meta_raw["dx_m"]) * float(meta_raw["H"])
    )

    # ---- 3. Run each estimator on the FULL stack to get q_est --------------
    q_ests: dict[str, Tuple[float, float]] = {}
    for m in args.methods:
        print(f"[run ] {m} ...", flush=True)
        try:
            q_all = np.asarray(run_baseline(m, stack, meta), dtype=np.float64)
            q_ests[m] = (float(q_all[theta, 0]), float(q_all[theta, 1]))
            err = float(np.hypot(q_ests[m][0] - gt_q[0], q_ests[m][1] - gt_q[1]))
            print(f"       q_est = (qy={q_ests[m][0]:+.3f}, qx={q_ests[m][1]:+.3f})  "
                  f"err = {err:.3f} px")
        except Exception as e:
            q_ests[m] = (float("nan"), float("nan"))
            print(f"       FAILED: {e}")

    # ---- 4. Build score maps + render --------------------------------------
    builders = {
        "pcvp":    lambda: build_pcvp_map(B0, Bp, Bm, OTF),
        "pca":     lambda: build_pca_map(Bp, fc_incoh_pix),
        "cor":     lambda: build_cor_map(B0, Bp, fc_incoh_pix),
        "flexsim": lambda: build_flexsim_map(
            raw_3p, dx_m=float(meta_raw["dx_m"]),
            lambda_em_m=float(meta_raw["lambda_em_m"]),
            NA_det=float(meta_raw["NA_det"]),
        ),
    }
    maps_norm: dict = {}
    for m in args.methods:
        print(f"[map ] {m} ...")
        maps_norm[m] = _normalise01(builders[m]())
        if args.html:
            out_html = os.path.join(
                args.out_dir, f"score_map_{m}_theta{theta}.html"
            )
            _plot_method_plotly(
                title=METHOD_TITLE[m],
                M=maps_norm[m],
                gt_q=gt_q,
                peak_q=q_ests[m],
                out_html=out_html,
                crop=args.crop,
                stride=args.stride,
                open_browser=not args.no_show,
            )

    # ---- 5. Per-method static matplotlib figures (PNG only) ---------------
    #         One independent Figure per (method, view) → 8 windows total for
    #         the 4-method default.  Legend is drawn only on the
    #         ``--legend-method`` panel (default: cor) to keep the other
    #         panels uncluttered.
    if not args.no_static:
        print(f"[stat] per-method 2D heatmaps + 3D surfaces ...")
        legend_m   = str(args.legend_method)
        # Colorbar is no longer drawn inline on any method; saved standalone.
        for m in args.methods:
            show_lgd = (m == legend_m)
            show_cb  = False
            _plot_static_2d(
                method=m, title=METHOD_TITLE[m], M=maps_norm[m],
                gt_q=gt_q, peak_q=q_ests[m],
                out_png=os.path.join(
                    args.out_dir, f"score_map_{m}_theta{theta}_2d.png"),
                crop=args.crop,
                show_legend=show_lgd,
                show_colorbar=show_cb,
            )
            _plot_static_3d(
                method=m, title=METHOD_TITLE[m], M=maps_norm[m],
                gt_q=gt_q, peak_q=q_ests[m],
                out_png=os.path.join(
                    args.out_dir, f"score_map_{m}_theta{theta}_3d.png"),
                crop=args.crop, stride=args.stride,
                show_legend=show_lgd,
            )
            _plot_static_2d_zoom(
                method=m, title=METHOD_TITLE[m], M=maps_norm[m],
                gt_q=gt_q, peak_q=q_ests[m],
                out_png=os.path.join(
                    args.out_dir, f"score_map_{m}_theta{theta}_2d_zoom20.png"),
                win_px=20,
                show_colorbar=show_cb,
                show_legend=show_lgd,
            )
        # Standalone colorbar (replaces the former inline PCVP colorbar).
        _save_standalone_colorbar(
            os.path.join(args.out_dir, f"score_map_colorbar_theta{theta}.png"),
            cmap_name=CMAP_NAME)
        if not args.no_show:
            plt.show()


if __name__ == "__main__":
    main()
