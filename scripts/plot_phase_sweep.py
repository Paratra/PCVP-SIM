"""Phase-accuracy figure for the paper.

Two-row layout (same as plot_noise_sweep.py):
  (a) main panel: log y [rad], full dBW range, 4 methods, N seeds per box
  (b) zoom:       linear y,     low-noise regime (dBW <= 26)

The y-axis defaults to **radians**, matching the PCA-SIM (Qian et al.,
eLight 2023) Fig.2 convention.  ``--unit deg`` switches to degrees.

Error metric (per method, seed, dBW, direction)
-----------------------------------------------
Two GT options stored by ``run_noise_sweep.py`` for each record:

  vs_ref  (default)
      phase_err = wrap_pi(phase_est_at_q_est  -  phase_ref_at_q_true_noiseless)
      Cancels each method's inherent fractional-q / O(2q) quantisation bias
      and isolates pure noise sensitivity.  This is the recommended view
      for cross-method noise-robustness comparisons.

  vs_meta
      phase_err = wrap_pi(phase_est_at_q_est  -  phase_gt_meta_canonical)
      where phase_gt_meta_canonical = π·(qx+qy) - meta.phase_offset_per_dir.
      Exposes each method's absolute phase accuracy including the
      integer-FFT-bin quantisation bias intrinsic to POP / IRT (~40-100°
      per direction) — useful when arguing that PCVP/ACR are inherently
      cleaner phase estimators than POP/IRT.

Per record, the array of per-direction errors is collapsed via mean(|.|).
A box at each (method, dBW) shows the distribution of those per-record
means across the seeds.

Input:  runs/noise_sweep_256_full.json
Output: figures/phase_sweep_256.png + .pdf
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))


_METHOD_ORDER = [
    # --- Sub-pixel q estimators (also emit phase estimates) ---
    "pcvp",
    "pca", "cor", "fairsim", "flexsim",
    # --- Integer-pixel / phase estimators — main interest for phase sweeps ---
    "pop", "acr", "irt",
    # ---- legacy / disabled methods kept so old JSON files still render ----
    "vp_ev", "vp_ev_free", "vp",
    "dcor",
]

_METHOD_COLOR = {
    # active sub-pixel q estimators
    "pcvp":        "#d62728",   # red (ours, PCVP = renamed EVP-SIM Phase A)
    "pca":         "#1f77b4",
    "cor":         "#2ca02c",
    "fairsim":     "#bcbd22",
    "flexsim":     "#7f7f7f",
    # active integer-pixel / phase estimators
    "pop":         "#ff7f0e",
    "acr":         "#9467bd",
    "irt":         "#8c564b",
    # legacy / disabled styles
    "vp_ev":       "#b22222",
    "vp_ev_free":  "#d62728",
    "vp":          "#ff9896",
    "dcor":        "#17becf",
}
_METHOD_LABEL = {
    # active sub-pixel q estimators
    "pcvp":       "PCVP (ours)",
    "pca":        "PCA-SIM",
    "cor":        "COR",
    "fairsim":    "fairSIM",
    "flexsim":    "FlexSIM",
    # active integer-pixel / phase estimators
    "pop":        "POP",
    "acr":        "ACR",
    "irt":        "IRT",
    # legacy / disabled labels
    "vp_ev":      "EVP-SIM (legacy)",
    "vp_ev_free": "PCVP (legacy key)",
    "vp":         "VP (legacy)",
    "dcor":       "dCOR-SIM",
}

_FLOOR_DEG = 1e-2
_FLOOR_RAD = 1e-4   # ~0.0057° — phase floor for log-scale display in radians


def _darken(hex_color: str, factor: float = 0.55) -> str:
    """Return a darker shade of ``hex_color`` for visible box outlines."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return "#{:02x}{:02x}{:02x}".format(
        max(0, min(255, int(r * factor))),
        max(0, min(255, int(g * factor))),
        max(0, min(255, int(b * factor))),
    )


# Phase error key to read from each record.  Determined at call time from
# the ``--metric`` and ``--unit`` CLI arguments; rebound by ``_group_records``.
# Default is the per-direction radian array; ``_group_records`` collapses to
# ``mean(|err|)`` per record/seed.  Matches the PCA-SIM eLight (Qian 2023)
# Fig.2 convention which plots phase RMSE on a log-rad axis.
_PHASE_ERR_KEY = "phase_err_vs_ref_rad"


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.family":        "DejaVu Sans",
        "font.size":          9,
        "axes.labelsize":     10,
        "axes.titlesize":     10,
        "legend.fontsize":    8,
        "xtick.labelsize":    8,
        "ytick.labelsize":    8,
        "lines.linewidth":    1.0,
        "axes.linewidth":     0.8,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "figure.dpi":         120,
    })


def _group_records(records: List[dict], key_name: str | None = None) -> Dict[tuple, List[float]]:
    """(method, dBW) -> list of per-seed mean phase error.

    ``key_name`` chooses the per-record phase-error field.  Both array
    fields (per-direction ``*_rad`` / ``*_deg``) and scalar fields (e.g.
    ``phase_err_vs_ref_deg_mean``) are accepted; arrays are collapsed via
    ``mean(|err|)`` per record so each box still shows one point per
    seed.  The default (``None``) uses ``_PHASE_ERR_KEY``.
    """
    field = key_name if key_name is not None else _PHASE_ERR_KEY
    out: Dict[tuple, List[float]] = defaultdict(list)
    for r in records:
        key = (r["method"], float(r["dBW"]))
        v = r.get(field, None)
        if v is None:
            continue
        if isinstance(v, (list, tuple, np.ndarray)):
            arr = np.asarray(v, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size > 0:
                out[key].append(float(np.mean(np.abs(arr))))
        else:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                out[key].append(fv)
    return out


def _draw_grouped_boxes(ax, groups, methods, dBW_list, *,
                         cluster_width: float = 0.9,
                         floor: float | None = None):
    n_m = len(methods)
    per_box_w = cluster_width / n_m
    xticks = np.arange(len(dBW_list), dtype=float)
    for mi, m in enumerate(methods):
        offset = (mi - (n_m - 1) / 2.0) * per_box_w
        positions = xticks + offset
        data = []
        for d in dBW_list:
            vals = groups.get((m, d), [])
            if not vals:
                data.append([np.nan])
                continue
            arr = np.asarray(vals, dtype=float)
            if floor is not None:
                arr = np.clip(arr, floor, None)
            data.append(arr.tolist())
        face = _METHOD_COLOR[m]
        edge = "#000000"  # solid black outline; see plot_noise_sweep.py
        bp = ax.boxplot(
            data, positions=positions, widths=per_box_w * 0.85,
            patch_artist=True, showfliers=False,
            medianprops=dict(color=edge, linewidth=0.9),
            whiskerprops=dict(color=edge, linewidth=0.9),
            capprops=dict(color=edge, linewidth=0.9),
            boxprops=dict(edgecolor=edge, linewidth=1.1),
            manage_ticks=False,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(face)
            patch.set_edgecolor(edge)
            patch.set_linewidth(1.1)
            patch.set_alpha(0.65)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(int(d)) for d in dBW_list])


def make_figure(json_path, out_png, out_pdf=None, *,
                main_y_range=None,
                metric: str = "vs_meta",
                unit: str = "rad",
                methods: List[str] | None = None) -> None:
    """Single-panel phase-error figure (no zoom subpanel).

    Defaults to ``--metric vs_meta`` (absolute phase accuracy against the
    analytical meta-derived GT) and PCVP + ACR only.  Pass ``methods``
    explicitly to include POP / IRT.
    """
    with open(json_path, "r") as f:
        payload = json.load(f)
    records = payload["records"]
    dBW_list = sorted({float(r["dBW"]) for r in records})

    unit_key = str(unit).strip().lower()
    if unit_key not in ("rad", "deg"):
        unit_key = "rad"

    field_map = {
        ("vs_ref",  "rad"): "phase_err_vs_ref_rad",
        ("vs_ref",  "deg"): "phase_err_vs_ref_deg",
        ("vs_meta", "rad"): "phase_err_vs_meta_rad",
        ("vs_meta", "deg"): "phase_err_vs_meta_deg",
    }
    metric_lc = str(metric).strip().lower()
    metric_key = field_map.get((metric_lc, unit_key))
    if metric_key is None:
        # Legacy fallback for older JSON files
        metric_key = "phase_err_deg_mean"
        unit_key = "deg"
    groups = _group_records(records, key_name=metric_key)

    # Default method list: PCVP + ACR only (the two sub-pixel phase
    # methods that don't have the integer-FFT-bin quantisation bias).
    if methods is None:
        methods = ["pcvp", "acr"]
    methods = [m for m in methods
               if any(k[0] == m for k in groups.keys())]
    if not methods:
        # Fall back to whatever methods are in the records
        methods = [m for m in _METHOD_ORDER
                   if any(k[0] == m for k in groups.keys())]

    # Unit-dependent display defaults.  Default y-range starts at 1e-3 per
    # the PCA-SIM (Qian 2023) Fig.2 convention.
    if unit_key == "rad":
        floor = _FLOOR_RAD
        if main_y_range is None:
            main_y_range = (1e-3, 2.0 * np.pi)
        unit_label = "rad"
        ref_lines = ((0.1,  "0.1 rad",  "0.3"),
                      (0.01, "0.01 rad", "0.5"))
    else:
        floor = _FLOOR_DEG
        if main_y_range is None:
            main_y_range = (1e-2, 360.0)
        unit_label = "deg"
        ref_lines = ((10.0, "10 deg", "0.3"),
                      (1.0,  "1 deg",  "0.5"))

    _setup_rc()
    fig, ax_main = plt.subplots(figsize=(11.0, 4.6))

    _draw_grouped_boxes(ax_main, groups, methods, dBW_list, floor=floor)
    ax_main.set_yscale("log")
    ax_main.set_ylim(*main_y_range)
    ax_main.set_ylabel(f"Phase error  [{unit_label}]")
    ax_main.set_xlabel("Gaussian noise power  [dBW]")
    (y_hi, lbl_hi, c_hi), (y_lo, lbl_lo, c_lo) = ref_lines
    ax_main.axhline(y_hi, color=c_hi, linewidth=0.6, linestyle="--", zorder=0)
    ax_main.text(len(dBW_list) - 0.5, y_hi * 1.1, lbl_hi, fontsize=7,
                 color=c_hi, ha="right", va="bottom")
    ax_main.axhline(y_lo, color=c_lo, linewidth=0.5, linestyle=":", zorder=0)
    ax_main.text(len(dBW_list) - 0.5, y_lo * 1.1, lbl_lo, fontsize=7,
                 color=c_lo, ha="right", va="bottom")
    ax_main.grid(axis="y", which="both", alpha=0.2, linestyle=":")

    legend_handles = [
        Patch(facecolor=_METHOD_COLOR[m], edgecolor="#000000",
              linewidth=1.1, alpha=0.75, label=_METHOD_LABEL[m])
        for m in methods
    ]
    ax_main.legend(handles=legend_handles, ncol=len(methods), loc="upper left",
                    framealpha=0.95, fontsize=8, borderpad=0.4)

    cfg = payload.get("config", {})
    Himg = int(cfg.get("H", 0))
    Wimg = int(cfg.get("W", 0))
    size_tag = f"{Himg}x{Wimg}" if Himg and Wimg else "synthetic"
    fig.suptitle(
        f"{len(methods)}-method phase accuracy vs. Gaussian noise"
        f"   |   {size_tag} microtubules, NA 0.8, lambda 525 nm"
        f"   |   n = {len(payload['seeds'])} seeds per box",
        fontsize=11, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_pdf:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")
    if out_pdf:
        print(f"wrote {out_pdf}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(_ROOT, "runs", "noise_sweep_256_full.json"))
    ap.add_argument("--out-png", default=os.path.join(_ROOT, "figures", "phase_sweep_256.png"))
    ap.add_argument("--out-pdf", default=os.path.join(_ROOT, "figures", "phase_sweep_256.pdf"))
    ap.add_argument("--main-y-min",   type=float, default=None,
                    help="Log-scale lower bound (rad if --unit rad else deg). "
                         "Default 1e-3 rad / 1e-2 deg.")
    ap.add_argument("--main-y-max",   type=float, default=None,
                    help="Log-scale upper bound. Default 2π rad / 360 deg.")
    ap.add_argument("--metric", choices=("vs_ref", "vs_meta"),
                    default="vs_meta",
                    help="Phase error reference (default 'vs_meta': analytical "
                         "GT from meta + convention shift; absolute phase "
                         "accuracy).  'vs_ref': per-seed per-method noiseless "
                         "self-reference; isolates noise-induced phase error.")
    ap.add_argument("--unit", choices=("rad", "deg"),
                    default="rad",
                    help="Phase error unit (default: rad, matching PCA-SIM "
                         "Qian 2023 Fig.2 convention).")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="Methods to plot.  Default: 'pcvp acr' (the two "
                         "sub-pixel phase methods without integer-FFT-bin "
                         "quantisation bias).  Pass e.g. 'pcvp pop acr irt' "
                         "to include POP / IRT.")
    args = ap.parse_args()
    yrange = None
    if args.main_y_min is not None or args.main_y_max is not None:
        unit_defaults = ((1e-3, 2.0 * np.pi) if args.unit == "rad"
                         else (1e-2, 360.0))
        y_lo = args.main_y_min if args.main_y_min is not None else unit_defaults[0]
        y_hi = args.main_y_max if args.main_y_max is not None else unit_defaults[1]
        yrange = (y_lo, y_hi)
    make_figure(args.json, args.out_png, args.out_pdf,
                 main_y_range=yrange,
                 metric=args.metric,
                 unit=args.unit,
                 methods=args.methods)


if __name__ == "__main__":
    main()
