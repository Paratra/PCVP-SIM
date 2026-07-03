"""Bar plot for the runtime benchmark (4 methods, N seeds each).

Bars show mean per-call wall-clock runtime (``time.perf_counter``); whisker
caps are ±1 std across the N seeds.  Each bar's exact ``mean ± std`` is
annotated above the cap.  Colours match the rest of the figures; black
edges follow the user-preferred bar style.

Input:  runs/runtime_benchmark.json
Output: figures/runtime_bar.png + .pdf
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))


_METHOD_COLOR = {
    "pcvp":    "#d62728",
    "pca":     "#1f77b4",
    "cor":     "#2ca02c",
    "fairsim": "#bcbd22",
    "flexsim": "#7f7f7f",
}
_METHOD_LABEL = {
    "pcvp":    "PCVP (ours)",
    "pca":     "PCA-SIM",
    "cor":     "COR",
    "fairsim": "fairSIM",
    "flexsim": "FlexSIM",
}


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.family":        "DejaVu Sans",
        "font.size":          10,
        "axes.labelsize":     11,
        "axes.titlesize":     11,
        "legend.fontsize":    9,
        "xtick.labelsize":    9,
        "ytick.labelsize":    9,
        "axes.linewidth":     0.9,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "figure.dpi":         120,
    })


def make_figure(json_path: str,
                out_png: str,
                out_pdf: str | None = None,
                log_y: bool = False) -> None:
    with open(json_path, "r") as f:
        data = json.load(f)

    cfg = data["config"]
    methods: List[str] = list(cfg["methods"])
    results: Dict[str, list] = data["results"]
    n_seeds = int(cfg["n_seeds"])
    Himg = int(cfg.get("H", 0))
    Wimg = int(cfg.get("W", 0))
    dBW  = float(cfg.get("noise_dBW", 0.0))

    means: List[float] = []
    stds:  List[float] = []
    medians: List[float] = []
    n_ok: List[int] = []
    for m in methods:
        times = np.asarray(
            [r["elapsed_s"] for r in results[m] if r.get("status") == "ok"],
            dtype=np.float64,
        )
        if times.size == 0:
            means.append(float("nan"))
            stds.append(float("nan"))
            medians.append(float("nan"))
            n_ok.append(0)
        else:
            means.append(float(times.mean()))
            stds.append(float(times.std()))
            medians.append(float(np.median(times)))
            n_ok.append(int(times.size))

    _setup_rc()
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    x = np.arange(len(methods))
    bars = ax.bar(
        x, means, yerr=stds, capsize=5,
        color=[_METHOD_COLOR.get(m, "#888888") for m in methods],
        edgecolor="#000000", linewidth=1.4, alpha=0.85,
        error_kw=dict(ecolor="#000000", linewidth=1.0, capthick=1.0),
    )

    # Annotate mean ± std on top of each bar (or just above the whisker cap)
    for i, m in enumerate(methods):
        if not np.isfinite(means[i]):
            continue
        y_top = means[i] + (stds[i] if np.isfinite(stds[i]) else 0.0)
        ax.text(
            i, y_top * 1.06,
            f"{means[i]:.2f} ± {stds[i]:.2f} s",
            ha="center", va="bottom", fontsize=9,
            fontweight="bold",
        )

    # Overlay individual seed points as a scatter strip for full distribution
    for i, m in enumerate(methods):
        times = np.asarray(
            [r["elapsed_s"] for r in results[m] if r.get("status") == "ok"],
            dtype=np.float64,
        )
        if times.size == 0:
            continue
        xs = np.full_like(times, float(i), dtype=np.float64)
        xs = xs + np.random.default_rng(0).uniform(-0.10, 0.10, size=times.size)
        ax.scatter(xs, times, s=10, color="#000000", alpha=0.35, zorder=3,
                    linewidths=0)

    ax.set_xticks(x)
    ax.set_xticklabels([_METHOD_LABEL.get(m, m) for m in methods])
    ax.set_ylabel("Runtime per call  [s]")
    if log_y:
        ax.set_yscale("log")
    else:
        # leave headroom for the annotation
        y_top_global = max(
            (means[i] + (stds[i] if np.isfinite(stds[i]) else 0.0))
            for i in range(len(methods)) if np.isfinite(means[i])
        )
        ax.set_ylim(0.0, y_top_global * 1.30)
    ax.grid(axis="y", alpha=0.25, linestyle=":")

    size_tag = f"{Himg}x{Wimg}" if Himg and Wimg else "synthetic"
    ax.set_title(
        f"Wavevector estimator runtime  |  {size_tag} microtubules, "
        f"dBW = {dBW:.0f}  |  n = {n_seeds} seeds",
        loc="left",
    )

    fig.tight_layout()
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
    ap.add_argument("--json", default=os.path.join(_ROOT, "runs", "runtime_benchmark.json"))
    ap.add_argument("--out-png", default=os.path.join(_ROOT, "figures", "runtime_bar.png"))
    ap.add_argument("--out-pdf", default=os.path.join(_ROOT, "figures", "runtime_bar.pdf"))
    ap.add_argument("--log-y", action="store_true",
                    help="Use log y-axis (useful if methods span >10x in runtime).")
    args = ap.parse_args()
    make_figure(args.json, args.out_png, args.out_pdf, log_y=args.log_y)


if __name__ == "__main__":
    main()
