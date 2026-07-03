"""One-stop plotting script for the saved sweep data.

This script reads the JSON files produced by ``run_noise_sweep.py``,
``run_runtime_benchmark.py`` and ``run_resolution_sweep.py``, and produces
four publication-style figures:

  1. ``wavevector``  — q-estimation error (pixels) vs Gaussian noise power.
                        Box-and-whisker, log y, one box per (method, dBW).
                        Source: ``runs/noise_sweep_128_dbw10-50.json``.
  2. ``phase``       — phase-estimation error (radians) vs Gaussian noise
                        power.  Same layout as (1).  Source: same JSON.
  3. ``runtime``     — per-call wall-clock runtime bar plot (mean ± std).
                        Source: ``runs/runtime_benchmark.json``.
  4. ``resolution``  — q error vs resolution-enhancement factor at fixed
                        dBW=36.  Source: ``runs/resolution_sweep/all_re_summary.json``.

The script is designed so that **every styling knob is a constant at the top
of the file** — colours, labels, figure size, axis limits, output paths,
default method subset — so that you can tweak figures by editing the
constants directly rather than wrangling CLI flags.

Usage
-----
Render every figure with default settings::

    python scripts/plot_from_saved.py --all

Render just one figure::

    python scripts/plot_from_saved.py wavevector
    python scripts/plot_from_saved.py phase
    python scripts/plot_from_saved.py runtime
    python scripts/plot_from_saved.py resolution

Override the input JSON path or the output filename for any kind::

    python scripts/plot_from_saved.py wavevector --json runs/noise_sweep_256.json --out figures/q_256.png

Subset methods for a kind::

    python scripts/plot_from_saved.py phase --methods pcvp acr

Restrict dBW range for noise sweeps::

    python scripts/plot_from_saved.py wavevector --dbw-min 20 --dbw-max 40

Switch phase units::

    python scripts/plot_from_saved.py phase --unit deg

Use the vs-reference (rather than vs-meta) phase metric::

    python scripts/plot_from_saved.py phase --metric vs_ref
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))

# ============================================================================
# *** EDIT BELOW *** — All styling, colours, default I/O paths live here.
# ============================================================================

# --- Default input files ----------------------------------------------------
DEFAULT_NOISE_JSON      = os.path.join(_ROOT, "runs", "noise_sweep_128_dbw10-50.json")
DEFAULT_RUNTIME_JSON    = os.path.join(_ROOT, "runs", "runtime_benchmark.json")
DEFAULT_RESOLUTION_JSON = os.path.join(_ROOT, "runs", "resolution_sweep", "all_re_summary.json")

# --- Default output files ---------------------------------------------------
DEFAULT_OUT_DIR = os.path.join(_ROOT, "figures")
DEFAULT_OUTPUTS = {
    "wavevector": "wavevector_sweep",   # extension is appended (.png + .pdf)
    "phase":      "phase_sweep",
    "runtime":    "runtime_bar",
    "resolution": "resolution_sweep",
}

# --- Method ordering, colours, labels (used by ALL figures) -----------------
METHOD_ORDER = [
    # sub-pixel q estimators
    "pcvp", "pca", "cor", "fairsim", "flexsim",
    # phase / integer-q estimators
    "pop", "acr", "irt",
    # historical keys, kept so legacy JSON files still render
    "vp_ev", "vp_ev_free", "vp", "dcor",
]
METHOD_COLOR: Dict[str, str] = {
    "pcvp":       "#d62728",
    "pca":        "#1f77b4",
    "cor":        "#2ca02c",
    "fairsim":    "#bcbd22",
    "flexsim":    "#7f7f7f",
    "pop":        "#ff7f0e",
    "acr":        "#9467bd",
    "irt":        "#8c564b",
    # legacy
    "vp_ev":      "#b22222",
    "vp_ev_free": "#d62728",
    "vp":         "#ff9896",
    "dcor":       "#17becf",
}
METHOD_LABEL: Dict[str, str] = {
    "pcvp":       "PCVP (ours)",
    "pca":        "PCA-SIM",
    "cor":        "COR",
    "fairsim":    "fairSIM",
    "flexsim":    "FlexSIM",
    "pop":        "POP",
    "acr":        "ACR",
    "irt":        "IRT",
    "vp_ev":      "EVP-SIM (legacy)",
    "vp_ev_free": "PCVP (legacy key)",
    "vp":         "VP (legacy)",
    "dcor":       "dCOR-SIM",
}

# --- Per-figure method allowlists (default; CLI ``--methods`` overrides) ----
DEFAULT_METHODS_WAVE       = ["pcvp", "pca", "cor", "flexsim"]
DEFAULT_METHODS_PHASE      = ["pcvp", "acr"]            # paper Fig.2-like selection
DEFAULT_METHODS_RUNTIME    = ["pcvp", "cor", "pca", "flexsim"]
DEFAULT_METHODS_RESOLUTION = ["pcvp", "cor", "pca", "flexsim"]

# --- Figure sizes (width, height) in inches ---------------------------------
FIGSIZE_WAVE       = (11.0, 4.6)
FIGSIZE_PHASE      = (11.0, 4.6)
FIGSIZE_RUNTIME    = ( 5.4, 5.4)
FIGSIZE_RESOLUTION = ( 8.5, 5.0)

# --- Axis limits ------------------------------------------------------------
# Wavevector y-axis (log, pixels)
YRANGE_WAVE  = (3e-3, 5e2)
# Phase y-axis (log, radians).  In degree mode multiply by 180/pi.
YRANGE_PHASE_RAD = (1e-3, 2 * np.pi)
YRANGE_PHASE_DEG = (1e-1, 360.0)

# Floors (clamp before log to avoid -inf)
FLOOR_PIX = 1e-3
FLOOR_RAD = 1e-4
FLOOR_DEG = FLOOR_RAD * 180.0 / np.pi

# --- Matplotlib rcParams (applied for every figure) -------------------------
# Full black box around every axes (all four spines on, black, slightly thicker
# than the matplotlib default).  Set ``"axes.spines.top": False`` etc. here if
# you want the open top/right spines back.
_RC = {
    "font.family":       "DejaVu Sans",
    "font.size":         13,
    "font.weight":       "bold",
    "axes.labelsize":    14,
    "axes.labelweight":  "bold",
    "axes.titlesize":    14,
    "axes.titleweight":  "bold",
    "legend.fontsize":   12,
    "xtick.labelsize":   12,
    "ytick.labelsize":   12,
    "lines.linewidth":   1.2,
    "axes.linewidth":    1.2,
    "axes.edgecolor":    "#000000",
    "axes.spines.top":   True,
    "axes.spines.right": True,
    "axes.spines.bottom": True,
    "axes.spines.left":   True,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "figure.dpi":        120,
}

# Box outline colour (used for every boxplot / bar plot)
EDGE_COLOR = "#000000"

# Faint vertical dividers between adjacent dBW groups (wavevector & phase
# boxplots).  Set ``DIVIDER_COLOR=None`` to disable.
DIVIDER_COLOR = "#888888"
DIVIDER_ALPHA = 0.25
DIVIDER_LINEWIDTH = 0.5
DIVIDER_LINESTYLE = "-"

# ============================================================================
# *** EDIT ABOVE *** — Helpers and rendering routines below.
# ============================================================================


def _setup_rc() -> None:
    plt.rcParams.update(_RC)


def _save(fig, out_stem: str, formats: Sequence[str] = ("png",)) -> None:
    os.makedirs(os.path.dirname(out_stem) or ".", exist_ok=True)
    for ext in formats:
        path = f"{out_stem}.{ext}"
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(f"  wrote {path}")


def _group_records_q(records: List[dict]) -> Dict[Tuple[str, float], List[float]]:
    out: Dict[Tuple[str, float], List[float]] = defaultdict(list)
    for r in records:
        v = r.get("err_mean_pix", float("nan"))
        if v is not None and np.isfinite(v):
            out[(r["method"], float(r["dBW"]))].append(float(v))
    return out


def _group_records_phase(
    records: List[dict],
    err_key_rad: str,
    unit: str,
) -> Dict[Tuple[str, float], List[float]]:
    """Collapse per-direction phase errors to mean(|err|) per record."""
    out: Dict[Tuple[str, float], List[float]] = defaultdict(list)
    for r in records:
        arr = r.get(err_key_rad)
        if arr is None:
            continue
        a = np.asarray(arr, dtype=np.float64)
        if a.size == 0:
            continue
        mean_abs = float(np.mean(np.abs(a)))
        if not np.isfinite(mean_abs):
            continue
        if unit == "deg":
            mean_abs = mean_abs * 180.0 / np.pi
        out[(r["method"], float(r["dBW"]))].append(mean_abs)
    return out


def _draw_grouped_boxes(
    ax,
    groups: Dict[Tuple[str, float], List[float]],
    methods: List[str],
    dBW_list: List[float],
    floor: Optional[float] = None,
    cluster_width: float = 0.9,
) -> np.ndarray:
    n_m = len(methods)
    per_box_w = cluster_width / n_m
    xticks = np.arange(len(dBW_list), dtype=float)
    for mi, m in enumerate(methods):
        offset = (mi - (n_m - 1) / 2.0) * per_box_w
        positions = xticks + offset
        data: List[List[float]] = []
        for d in dBW_list:
            vals = groups.get((m, d), [])
            if not vals:
                data.append([np.nan])
                continue
            arr = np.asarray(vals, dtype=float)
            if floor is not None:
                arr = np.clip(arr, floor, None)
            data.append(arr.tolist())
        face = METHOD_COLOR.get(m, "#888888")
        bp = ax.boxplot(
            data, positions=positions, widths=per_box_w * 0.85,
            patch_artist=True, showfliers=False,
            medianprops=dict(color=EDGE_COLOR, linewidth=0.9),
            whiskerprops=dict(color=EDGE_COLOR, linewidth=0.9),
            capprops=dict(color=EDGE_COLOR, linewidth=0.9),
            boxprops=dict(edgecolor=EDGE_COLOR, linewidth=1.1),
            manage_ticks=False,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(face)
            patch.set_edgecolor(EDGE_COLOR)
            patch.set_linewidth(1.1)
            patch.set_alpha(0.65)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(int(d)) for d in dBW_list])

    # Faint vertical dividers between adjacent dBW groups, for visual
    # separation when many methods are clustered per dBW.
    if DIVIDER_COLOR is not None and len(xticks) > 1:
        for i in range(len(xticks) - 1):
            ax.axvline(
                xticks[i] + 0.5,
                color=DIVIDER_COLOR,
                alpha=DIVIDER_ALPHA,
                linewidth=DIVIDER_LINEWIDTH,
                linestyle=DIVIDER_LINESTYLE,
                zorder=0,
            )
    return xticks


# ----------------------------------------------------------------------------
# 1. Wavevector figure
# ----------------------------------------------------------------------------

def plot_wavevector(
    json_path: str,
    out_stem: str,
    methods: Optional[Sequence[str]] = None,
    dbw_min: Optional[float] = None,
    dbw_max: Optional[float] = None,
) -> None:
    with open(json_path) as f:
        payload = json.load(f)
    records = payload["records"]
    if dbw_min is not None:
        records = [r for r in records if float(r["dBW"]) >= dbw_min]
    if dbw_max is not None:
        records = [r for r in records if float(r["dBW"]) <= dbw_max]
    dBW_list = sorted({float(r["dBW"]) for r in records})
    groups = _group_records_q(records)

    methods_used = list(methods) if methods else [
        m for m in METHOD_ORDER
        if m in DEFAULT_METHODS_WAVE and any(k[0] == m for k in groups.keys())
    ]
    if not methods_used:
        methods_used = [m for m in METHOD_ORDER if any(k[0] == m for k in groups.keys())]

    _setup_rc()
    fig, ax = plt.subplots(figsize=FIGSIZE_WAVE)
    _draw_grouped_boxes(ax, groups, methods_used, dBW_list, floor=FLOOR_PIX)
    ax.set_yscale("log")
    ax.set_ylim(*YRANGE_WAVE)
    ax.set_ylabel("Wavevector error  [pixels]")
    ax.set_xlabel("Gaussian noise power  [dBW]")
    ax.axhline(1.0, color="0.3", linewidth=0.6, linestyle="--", zorder=0)
    ax.text(len(dBW_list) - 0.5, 1.25, "1 pix", fontsize=11, fontweight="bold",
            color="0.25", ha="right", va="bottom")
    ax.axhline(0.1, color="0.6", linewidth=0.5, linestyle=":", zorder=0)
    ax.text(len(dBW_list) - 0.5, 0.115, "0.1 pix", fontsize=11, fontweight="bold",
            color="0.45", ha="right", va="bottom")
    ax.grid(axis="y", which="both", alpha=0.2, linestyle=":", zorder=0)

    handles = [
        Patch(facecolor=METHOD_COLOR[m], edgecolor=EDGE_COLOR,
              linewidth=1.1, alpha=0.75, label=METHOD_LABEL[m])
        for m in methods_used
    ]
    ax.legend(handles=handles, ncol=len(methods_used), loc="upper left",
              framealpha=0.95, borderpad=0.4)

    cfg = payload.get("config", {})
    Himg, Wimg = int(cfg.get("H", 0)), int(cfg.get("W", 0))
    size_tag = f"{Himg}x{Wimg}" if Himg and Wimg else "synthetic"
    n_seeds = len(payload.get("seeds", []))
    fig.suptitle(
        f"Wavevector accuracy vs noise   |   {size_tag} microtubules   "
        f"|   n = {n_seeds} seeds per box",
        fontsize=14, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out_stem)


# ----------------------------------------------------------------------------
# 2. Phase figure
# ----------------------------------------------------------------------------

def plot_phase(
    json_path: str,
    out_stem: str,
    methods: Optional[Sequence[str]] = None,
    metric: str = "vs_meta",          # "vs_meta" or "vs_ref"
    unit: str = "rad",                # "rad" or "deg"
    dbw_min: Optional[float] = None,
    dbw_max: Optional[float] = None,
) -> None:
    key = f"phase_err_{metric}_rad"
    floor = FLOOR_RAD if unit == "rad" else FLOOR_DEG
    yrange = YRANGE_PHASE_RAD if unit == "rad" else YRANGE_PHASE_DEG

    with open(json_path) as f:
        payload = json.load(f)
    records = payload["records"]
    if dbw_min is not None:
        records = [r for r in records if float(r["dBW"]) >= dbw_min]
    if dbw_max is not None:
        records = [r for r in records if float(r["dBW"]) <= dbw_max]
    dBW_list = sorted({float(r["dBW"]) for r in records})
    groups = _group_records_phase(records, err_key_rad=key, unit=unit)

    methods_used = list(methods) if methods else [
        m for m in METHOD_ORDER
        if m in DEFAULT_METHODS_PHASE and any(k[0] == m for k in groups.keys())
    ]
    if not methods_used:
        methods_used = [m for m in METHOD_ORDER if any(k[0] == m for k in groups.keys())]

    _setup_rc()
    fig, ax = plt.subplots(figsize=FIGSIZE_PHASE)
    _draw_grouped_boxes(ax, groups, methods_used, dBW_list, floor=floor)
    ax.set_yscale("log")
    ax.set_ylim(*yrange)
    ax.set_ylabel(f"Phase error  [{ 'rad' if unit == 'rad' else 'deg' }]")
    ax.set_xlabel("Gaussian noise power  [dBW]")
    ax.grid(axis="y", which="both", alpha=0.2, linestyle=":", zorder=0)

    handles = [
        Patch(facecolor=METHOD_COLOR[m], edgecolor=EDGE_COLOR,
              linewidth=1.1, alpha=0.75, label=METHOD_LABEL[m])
        for m in methods_used
    ]
    ax.legend(handles=handles, ncol=len(methods_used), loc="upper left",
              framealpha=0.95, borderpad=0.4)

    cfg = payload.get("config", {})
    Himg, Wimg = int(cfg.get("H", 0)), int(cfg.get("W", 0))
    size_tag = f"{Himg}x{Wimg}" if Himg and Wimg else "synthetic"
    n_seeds = len(payload.get("seeds", []))
    fig.suptitle(
        f"Phase accuracy ({metric.replace('_', ' ')})   |   {size_tag} microtubules   "
        f"|   n = {n_seeds} seeds per box",
        fontsize=14, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out_stem)


# ----------------------------------------------------------------------------
# 3. Runtime bar plot
# ----------------------------------------------------------------------------

def plot_runtime(
    json_path: str,
    out_stem: str,
    methods: Optional[Sequence[str]] = None,
    log_y: bool = False,
) -> None:
    with open(json_path) as f:
        data = json.load(f)
    cfg = data["config"]
    available = list(cfg["methods"])
    methods_used = list(methods) if methods else [m for m in available
                                                  if m in DEFAULT_METHODS_RUNTIME]
    if not methods_used:
        methods_used = available

    results = data["results"]
    means: List[float] = []
    stds:  List[float] = []
    per_method_times: Dict[str, np.ndarray] = {}
    for m in methods_used:
        t = np.asarray(
            [r["elapsed_s"] for r in results.get(m, []) if r.get("status") == "ok"],
            dtype=np.float64,
        )
        per_method_times[m] = t
        if t.size == 0:
            means.append(float("nan")); stds.append(float("nan"))
        else:
            means.append(float(t.mean())); stds.append(float(t.std()))

    _setup_rc()
    fig, ax = plt.subplots(figsize=FIGSIZE_RUNTIME)
    x = np.arange(len(methods_used))
    ax.bar(
        x, means, yerr=stds, capsize=5,
        color=[METHOD_COLOR.get(m, "#888888") for m in methods_used],
        edgecolor=EDGE_COLOR, linewidth=1.4, alpha=0.85,
        error_kw=dict(ecolor=EDGE_COLOR, linewidth=1.0, capthick=1.0),
    )
    # Annotate ``mean / ±std s`` above each bar, on two lines so the label
    # stays narrower than the bar (so the figure fits in a paper column).
    for i, m in enumerate(methods_used):
        if not np.isfinite(means[i]):
            continue
        y_top = means[i] + (stds[i] if np.isfinite(stds[i]) else 0.0)
        ax.text(i, y_top * 1.06,
                f"{means[i]:.2f}\n± {stds[i]:.2f} s",
                ha="center", va="bottom", fontsize=12, fontweight="bold",
                linespacing=0.95)
    # Overlay individual seed times as a jittered scatter
    rng = np.random.default_rng(0)
    for i, m in enumerate(methods_used):
        t = per_method_times[m]
        if t.size == 0:
            continue
        xs = np.full_like(t, float(i)) + rng.uniform(-0.10, 0.10, size=t.size)
        ax.scatter(xs, t, s=10, color=EDGE_COLOR, alpha=0.35, zorder=3, linewidths=0)

    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABEL.get(m, m) for m in methods_used],
                       rotation=15, ha="right")
    ax.set_ylabel("Runtime per call  [s]")
    if log_y:
        ax.set_yscale("log")
    else:
        y_top = max((means[i] + (stds[i] if np.isfinite(stds[i]) else 0.0))
                    for i in range(len(methods_used)) if np.isfinite(means[i]))
        # Extra headroom for the two-line annotation above the tallest bar.
        ax.set_ylim(0.0, y_top * 1.42)
    ax.grid(axis="y", alpha=0.25, linestyle=":")

    H, W = int(cfg.get("H", 0)), int(cfg.get("W", 0))
    dBW = float(cfg.get("noise_dBW", 0.0))
    n   = int(cfg.get("n_seeds", 0))
    size_tag = f"{H}x{W}" if H and W else "synthetic"
    ax.set_title(
        f"Wavevector estimator runtime  |  {size_tag} microtubules, "
        f"dBW = {dBW:.0f}  |  n = {n} seeds",
        loc="left",
    )
    fig.tight_layout()
    _save(fig, out_stem)


# ----------------------------------------------------------------------------
# 4. Resolution sweep (q error vs RE factor)
# ----------------------------------------------------------------------------

def plot_resolution(
    json_path: str,
    out_stem: str,
    methods: Optional[Sequence[str]] = None,
    log_y: bool = True,
) -> None:
    with open(json_path) as f:
        payload = json.load(f)
    runs = payload["runs"]
    re_vals = [float(r["re_factor"]) for r in runs]

    # Determine the method set from the first run that has results
    available: List[str] = []
    for r in runs:
        if r.get("methods"):
            available = list(r["methods"].keys())
            break
    methods_used = list(methods) if methods else [
        m for m in METHOD_ORDER
        if m in DEFAULT_METHODS_RESOLUTION and m in available
    ]
    if not methods_used:
        methods_used = available

    # err_mean_pix per (method, re)
    series: Dict[str, List[float]] = {m: [] for m in methods_used}
    for r in runs:
        for m in methods_used:
            v = r.get("methods", {}).get(m, {}).get("q_err_mean_pix", float("nan"))
            series[m].append(float(v) if v is not None else float("nan"))

    _setup_rc()
    fig, ax = plt.subplots(figsize=FIGSIZE_RESOLUTION)
    for m in methods_used:
        y = np.asarray(series[m], dtype=np.float64)
        # Clip to display floor on log axis
        if log_y:
            y = np.where(np.isfinite(y), np.maximum(y, FLOOR_PIX), np.nan)
        ax.plot(re_vals, y, marker="o", linewidth=1.6,
                color=METHOD_COLOR.get(m, "#888888"),
                markeredgecolor=EDGE_COLOR, markeredgewidth=0.6,
                label=METHOD_LABEL.get(m, m))

    ax.set_xlabel("Resolution-enhancement factor")
    ax.set_ylabel("Wavevector error  [pixels]")
    if log_y:
        ax.set_yscale("log")
    ax.axhline(1.0, color="0.3", linewidth=0.6, linestyle="--", zorder=0)
    ax.axhline(0.1, color="0.6", linewidth=0.5, linestyle=":", zorder=0)
    ax.grid(axis="both", which="both", alpha=0.25, linestyle=":")
    ax.legend(ncol=len(methods_used), loc="upper left", framealpha=0.95)

    cfg = payload.get("config", {})
    H, W = int(cfg.get("H", 0)), int(cfg.get("W", 0))
    dBW  = float(cfg.get("noise_dBW", 0.0))
    size_tag = f"{H}x{W}" if H and W else "synthetic"
    ax.set_title(
        f"Wavevector error vs resolution enhancement  |  {size_tag}, dBW = {dBW:.0f}",
        loc="left",
    )
    fig.tight_layout()
    _save(fig, out_stem)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _dispatch(kind: str, args: argparse.Namespace) -> None:
    if kind == "wavevector":
        plot_wavevector(
            json_path=args.json or DEFAULT_NOISE_JSON,
            out_stem=args.out or os.path.join(DEFAULT_OUT_DIR, DEFAULT_OUTPUTS["wavevector"]),
            methods=args.methods,
            dbw_min=args.dbw_min,
            dbw_max=args.dbw_max,
        )
    elif kind == "phase":
        plot_phase(
            json_path=args.json or DEFAULT_NOISE_JSON,
            out_stem=args.out or os.path.join(DEFAULT_OUT_DIR, DEFAULT_OUTPUTS["phase"]),
            methods=args.methods,
            metric=args.metric,
            unit=args.unit,
            dbw_min=args.dbw_min,
            dbw_max=args.dbw_max,
        )
    elif kind == "runtime":
        plot_runtime(
            json_path=args.json or DEFAULT_RUNTIME_JSON,
            out_stem=args.out or os.path.join(DEFAULT_OUT_DIR, DEFAULT_OUTPUTS["runtime"]),
            methods=args.methods,
            log_y=args.log_y,
        )
    elif kind == "resolution":
        plot_resolution(
            json_path=args.json or DEFAULT_RESOLUTION_JSON,
            out_stem=args.out or os.path.join(DEFAULT_OUT_DIR, DEFAULT_OUTPUTS["resolution"]),
            methods=args.methods,
            log_y=not args.linear_y,
        )
    else:
        raise SystemExit(f"unknown kind: {kind}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plot saved sweep JSON data. Edit constants at top of file to tweak.",
    )
    ap.add_argument("kind", nargs="?",
                    choices=["wavevector", "phase", "runtime", "resolution"],
                    help="Which figure to render. Omit and pass --all to do all four.")
    ap.add_argument("--all", action="store_true",
                    help="Render every figure (wavevector, phase, runtime, resolution).")
    ap.add_argument("--json", default=None,
                    help="Override input JSON path (default depends on kind).")
    ap.add_argument("--out",  default=None,
                    help="Override output file stem; .png is appended.")
    ap.add_argument("--no-show", action="store_true",
                    help="Save PNGs without opening interactive windows.")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="Subset of methods to include.")
    ap.add_argument("--dbw-min", type=float, default=None,
                    help="Lower bound on dBW (wavevector/phase only).")
    ap.add_argument("--dbw-max", type=float, default=None,
                    help="Upper bound on dBW (wavevector/phase only).")
    ap.add_argument("--metric", choices=["vs_meta", "vs_ref"], default="vs_meta",
                    help="Phase error reference (phase only).")
    ap.add_argument("--unit", choices=["rad", "deg"], default="rad",
                    help="Phase error unit (phase only).")
    ap.add_argument("--log-y", action="store_true",
                    help="Use log y-axis (runtime only).")
    ap.add_argument("--linear-y", action="store_true",
                    help="Use linear y-axis (resolution only; default is log).")
    args = ap.parse_args()

    if args.all:
        if args.out is not None:
            print("note: --out is ignored with --all (each kind uses its own default name)")
        if args.json is not None:
            print("note: --json is ignored with --all (each kind uses its own default JSON)")
        for k in ("wavevector", "phase", "runtime", "resolution"):
            print(f"--- {k} ---")
            args_k = argparse.Namespace(**vars(args))
            args_k.out = None   # force per-kind default output stem
            args_k.json = None  # force per-kind default input path
            try:
                _dispatch(k, args_k)
            except FileNotFoundError as e:
                print(f"  skipped ({e})")
        if not args.no_show:
            plt.show()
        return

    if not args.kind:
        ap.error("provide a 'kind' argument or use --all")
    print(f"--- {args.kind} ---")
    _dispatch(args.kind, args)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
