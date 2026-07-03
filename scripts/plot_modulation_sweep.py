"""Modulation-depth figure for the paper.

Same two-row layout as plot_noise_sweep.py:
  (a) main panel: linear y, full dBW range, 11 methods, 10 seeds per box
  (b) zoom: linear y, low-noise regime (dBW <= 26)

Error metric
------------
Per (method, seed, dBW, direction):
    mod_err = |mod_est_at_q_est  -  mod_ref_at_q_true|
where
  - mod_est_at_q_est  : shared extractor (2 * |alpha_plus|) on the noisy
                        stack at each method's q_est.
  - mod_ref_at_q_true : shared extractor (2 * |alpha_plus|) on the
                        NOISELESS stack at q_true, per seed.  This bakes
                        in the extractor's OTF-weighted normalisation so
                        the reported number is the genuine combined
                        effect of (q_est error + additive noise) on the
                        measured modulation.

Then box = distribution of ``mean over directions of |mod_err|`` over the
10 seeds at a fixed (method, dBW).

Input:  runs/noise_sweep_256_full.json
Output: figures/modulation_sweep_256.png + .pdf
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
    # --- Sub-pixel q estimators ---
    "pcvp",
    "pca", "cor", "fairsim", "flexsim",
    # --- Integer-pixel / phase estimators ---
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


def _darken(hex_color: str, factor: float = 0.55) -> str:
    """Return a darker shade of ``hex_color`` for visible box outlines."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return "#{:02x}{:02x}{:02x}".format(
        max(0, min(255, int(r * factor))),
        max(0, min(255, int(g * factor))),
        max(0, min(255, int(b * factor))),
    )


# Modulation error key selected by the CLI; rebound by ``_group_records``.
_MOD_ERR_KEY = "mod_err_abs_mean"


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
    """(method, dBW) -> list of per-seed mean |mod err|.

    ``key_name`` chooses the per-record field; default reads
    ``_MOD_ERR_KEY`` which the CLI sets to either
    ``mod_err_vs_ref_abs_mean`` or ``mod_err_vs_meta_abs_mean``.
    """
    field = key_name if key_name is not None else _MOD_ERR_KEY
    out: Dict[tuple, List[float]] = defaultdict(list)
    for r in records:
        key = (r["method"], float(r["dBW"]))
        v = r.get(field, np.nan)
        if v is not None and np.isfinite(v):
            out[key].append(float(v))
    return out


def _draw_grouped_boxes(ax, groups, methods, dBW_list, *,
                         cluster_width: float = 0.9):
    n_m = len(methods)
    per_box_w = cluster_width / n_m
    xticks = np.arange(len(dBW_list), dtype=float)
    for mi, m in enumerate(methods):
        offset = (mi - (n_m - 1) / 2.0) * per_box_w
        positions = xticks + offset
        data = []
        for d in dBW_list:
            vals = groups.get((m, d), [])
            data.append(list(vals) if vals else [np.nan])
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
                zoom_dbw_max=26.0, zoom_y_max=0.12,
                main_y_range=(0.0, 2.5),
                metric: str = "vs_ref") -> None:
    with open(json_path, "r") as f:
        payload = json.load(f)
    records = payload["records"]
    dBW_list = sorted({float(r["dBW"]) for r in records})

    metric_key = {
        "vs_ref":  "mod_err_vs_ref_abs_mean",
        "vs_meta": "mod_err_vs_meta_abs_mean",
    }.get(str(metric).strip().lower())
    if metric_key is None:
        # Fall back to the legacy field name for older JSON files.
        metric_key = "mod_err_abs_mean"
    groups = _group_records(records, key_name=metric_key)

    methods = [m for m in _METHOD_ORDER
               if any(k[0] == m for k in groups.keys())]

    _setup_rc()
    fig = plt.figure(figsize=(11.0, 7.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1.0], hspace=0.30)
    ax_main = fig.add_subplot(gs[0, 0])
    ax_zoom = fig.add_subplot(gs[1, 0])

    _draw_grouped_boxes(ax_main, groups, methods, dBW_list)
    ax_main.set_ylim(*main_y_range)
    metric_label = {
        "vs_ref":  "|m_est - m_noiseless_ref|",
        "vs_meta": "|m_est - meta['contrast']|",
    }.get(str(metric).strip().lower(), "")
    ax_main.set_ylabel(f"Modulation error  {metric_label}")
    ax_main.set_xlabel("Gaussian noise power  [dBW]")
    ax_main.grid(axis="y", alpha=0.2, linestyle=":")
    ax_main.set_title(f"(a)  All dBW levels  (n = {len(payload['seeds'])} seeds per box)",
                       fontsize=10, loc="left")

    legend_handles = [
        Patch(facecolor=_METHOD_COLOR[m], edgecolor="#000000",
              linewidth=1.1, alpha=0.75, label=_METHOD_LABEL[m])
        for m in methods
    ]
    ax_main.legend(handles=legend_handles, ncol=3, loc="upper left",
                    framealpha=0.95, fontsize=8, borderpad=0.4)

    zoom_dBW = [d for d in dBW_list if d <= zoom_dbw_max]
    _draw_grouped_boxes(ax_zoom, groups, methods, zoom_dBW)
    ax_zoom.set_ylim(0.0, zoom_y_max)
    ax_zoom.set_xlabel("Gaussian noise power  [dBW]")
    ax_zoom.set_ylabel("Modulation error")
    ax_zoom.grid(axis="y", alpha=0.25, linestyle=":")
    ax_zoom.set_title(f"(b)  Zoom: low-noise regime (dBW <= {int(zoom_dbw_max)})",
                       fontsize=10, loc="left")

    cfg = payload.get("config", {})
    Himg = int(cfg.get("H", 0))
    Wimg = int(cfg.get("W", 0))
    size_tag = f"{Himg}x{Wimg}" if Himg and Wimg else "synthetic"
    fig.suptitle(
        f"{len(methods)}-method modulation accuracy vs. Gaussian noise"
        f"   |   {size_tag} microtubules, NA 0.8, lambda 525 nm",
        fontsize=11, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))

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
    ap.add_argument("--out-png", default=os.path.join(_ROOT, "figures", "modulation_sweep_256.png"))
    ap.add_argument("--out-pdf", default=os.path.join(_ROOT, "figures", "modulation_sweep_256.pdf"))
    ap.add_argument("--zoom-dbw-max", type=float, default=26.0)
    ap.add_argument("--zoom-y-max",   type=float, default=0.12)
    ap.add_argument("--main-y-min",   type=float, default=0.0)
    ap.add_argument("--main-y-max",   type=float, default=2.5)
    ap.add_argument("--metric", choices=("vs_ref", "vs_meta"),
                    default="vs_ref",
                    help="Modulation error reference.  'vs_ref' (default): "
                         "per-seed self-reference (noiseless extractor output "
                         "at q_true), isolates noise-induced modulation "
                         "deviation.  'vs_meta': error vs meta['contrast'] "
                         "directly; exposes calibration mismatch between "
                         "2·|α| and the true ``c``.")
    args = ap.parse_args()
    make_figure(args.json, args.out_png, args.out_pdf,
                 zoom_dbw_max=args.zoom_dbw_max,
                 zoom_y_max=args.zoom_y_max,
                 main_y_range=(args.main_y_min, args.main_y_max),
                 metric=args.metric)


if __name__ == "__main__":
    main()
