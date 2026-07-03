"""Generate publication figures from runs/ JSON data."""
from __future__ import annotations

import json
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_here, os.pardir))
if _root not in sys.path:
    sys.path.insert(0, _root)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from viz.plots import (
    plot_rmse_vs_photons,
    plot_ablation,
    plot_q_scatter,
    _setup_rc,
    _METHOD_COLORS,
    _METHOD_LABEL,
)

FIG_DIR = os.path.join(_root, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _load_sweep():
    with open(os.path.join(_root, "runs", "full_sweep.json")) as f:
        return json.load(f)


def _load_ablation():
    with open(os.path.join(_root, "runs", "ablation.json")) as f:
        return json.load(f)


def fig_headline_rmse_with_crb(sweep):
    """Fig 1: RMSE vs Iph at c=0.9 with CRB overlay (the money plot)."""
    out = os.path.join(FIG_DIR, "fig1_rmse_vs_photons_c0p9.png")
    plot_rmse_vs_photons(sweep, out, contrast=0.9, include_crb=True)
    print(f"  -> {out}")

    out2 = os.path.join(FIG_DIR, "fig1b_rmse_vs_photons_c0p6.png")
    plot_rmse_vs_photons(sweep, out2, contrast=0.6, include_crb=True)
    print(f"  -> {out2}")


def fig_two_panel_rmse(sweep):
    """Fig 2: two-panel RMSE vs Iph at c=0.6 and c=0.9 for paper."""
    _setup_rc()
    rmse_tab = sweep["rmse_table"]
    crb_tab = sweep.get("crb_table", {})
    methods_order = ["vp_robust", "vp", "cor", "pca", "flexsim", "pop", "acr", "irt", "dcor"]
    methods_seen = {k.split("|")[0] for k in rmse_tab.keys()}
    methods = [m for m in methods_order if m in methods_seen]
    Iphs_seen = sorted({float(k.split("|")[1]) for k in rmse_tab.keys()})

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, c in zip(axes, [0.6, 0.9]):
        for m in methods:
            xs, ys, es = [], [], []
            for I in Iphs_seen:
                key = f"{m}|{I}|{float(c)}"
                if key not in rmse_tab:
                    continue
                xs.append(float(I))
                ys.append(float(rmse_tab[key]["rmse_overall"]))
                es.append(float(np.mean(rmse_tab[key]["std_per_dir"])))
            if not xs:
                continue
            xs = np.asarray(xs); ys = np.asarray(ys)
            is_ours = (m == "vp_robust")
            ax.loglog(xs, ys, "o-", color=_METHOD_COLORS.get(m, "#555"),
                      label=_METHOD_LABEL.get(m, m),
                      linewidth=2.6 if is_ours else (1.8 if m == "vp" else 1.3),
                      markersize=8 if is_ours else (6 if m == "vp" else 5),
                      zorder=4 if is_ours else (3 if m == "vp" else 2))
        # CRB overlay
        xs, ys = [], []
        for I in Iphs_seen:
            key = f"{float(I)}|{float(c)}"
            if key in crb_tab:
                xs.append(float(I))
                ys.append(float(np.mean(np.asarray(crb_tab[key]["crb_norm_pix"]))))
        if xs:
            ax.loglog(xs, ys, "k--", label="CRB (Poisson)",
                      linewidth=1.5, zorder=1)
        ax.set_xlabel(r"Photons per pixel  $I_{\mathrm{ph}}$")
        ax.set_title(f"contrast  $c_d = {c}$")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel(r"$\|\hat{\mathbf{p}}_d - \mathbf{p}_d\|$  RMSE (pixels)")
    axes[0].legend(frameon=False, loc="lower left", ncol=2, fontsize=8)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_rmse_twopanel.png")
    plt.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def fig_ablation(abl):
    """Fig 3: VP-SIM ablation bar chart at each Iph."""
    _setup_rc()
    # Canonicalize: make by_I keys floats and sorted.
    results = {}
    for cfg, by_I in abl["results"].items():
        results[cfg] = {float(k): v for k, v in by_I.items()}

    Iphs = sorted(results["full"].keys())
    cfgs = ["full", "no_subpixel", "no_wiener", "no_smoothing",
            "harsh_otf_thresh", "soft_otf_thresh", "no_stage2", "beta0"]
    cfgs = [c for c in cfgs if c in results]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    n_cfgs = len(cfgs)
    n_Iph = len(Iphs)
    w = 0.8 / n_Iph
    x = np.arange(n_cfgs)
    cmap = plt.get_cmap("viridis")
    for j, I in enumerate(Iphs):
        ys = [results[c][I]["rmse_overall"] for c in cfgs]
        ax.bar(x + (j - (n_Iph - 1) / 2) * w, ys, width=w,
               label=fr"$I_{{\mathrm{{ph}}}}={int(I)}$",
               color=cmap(0.15 + 0.8 * j / max(1, n_Iph - 1)),
               edgecolor="k", linewidth=0.6)
    ax.set_yscale("log")
    labels_map = {
        "full": "full\n(all enabled)",
        "no_subpixel": "no subpixel\nrefinement",
        "no_wiener": r"no Wiener" + "\nband eq.",
        "no_smoothing": "no Gaussian\nsmoothing",
        "harsh_otf_thresh": "OTF thresh\n0.30",
        "soft_otf_thresh": "OTF thresh\n0.01",
        "no_stage2": "no stage-2\nreweight",
        "beta0": r"$\beta=0$" + "\n(uniform w)",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([labels_map.get(c, c) for c in cfgs], fontsize=8.5)
    ax.set_ylabel(r"RMSE (pixels)")
    ax.set_title(r"VP-SIM component ablation (microtubules, $c_d=0.9$)")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9)
    ax.axhline(results["full"][Iphs[-1]]["rmse_overall"], color="red",
               linestyle=":", linewidth=1, alpha=0.5)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_ablation.png")
    plt.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def fig_vp_crb_gap(sweep):
    """Fig 4: VP/CRB efficiency ratio vs Iph."""
    _setup_rc()
    rmse_tab = sweep["rmse_table"]
    crb_tab = sweep["crb_table"]
    Iphs_seen = sorted({float(k.split("|")[1]) for k in rmse_tab.keys()})

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for c, marker, color in [(0.6, "s", "#555"), (0.9, "o", "#d62728")]:
        xs, ys_vp, ys_crb = [], [], []
        for I in Iphs_seen:
            k_vp = f"vp|{I}|{c}"; k_crb = f"{float(I)}|{c}"
            if k_vp in rmse_tab and k_crb in crb_tab:
                xs.append(float(I))
                ys_vp.append(rmse_tab[k_vp]["rmse_overall"])
                ys_crb.append(float(np.mean(crb_tab[k_crb]["crb_norm_pix"])))
        if not xs:
            continue
        ratios = np.asarray(ys_vp) / np.asarray(ys_crb)
        ax.semilogx(xs, ratios, "-" + marker,
                    label=fr"$c_d={c}$", color=color, markersize=7, linewidth=1.8)
    ax.axhline(1, color="k", linewidth=1, linestyle="--", alpha=0.6)
    ax.text(110, 1.1, "CRB (theoretical limit)", fontsize=8, color="k")
    ax.set_xlabel(r"Photons per pixel  $I_{\mathrm{ph}}$")
    ax.set_ylabel(r"RMSE$_{\mathrm{VP}}$ / RMSE$_{\mathrm{CRB}}$")
    ax.set_title("VP-SIM efficiency: distance from Cram\u00e9r-Rao bound")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(0.8, None)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_vp_crb_gap.png")
    plt.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def fig_scatter_low_snr(sweep):
    """Fig 5: per-method error scatter at Iph=300, c=0.9."""
    out = os.path.join(FIG_DIR, "fig5_scatter_iph300_c0p9.png")
    plot_q_scatter(sweep["records"], out, Iph=300.0, contrast=0.9)
    print(f"  -> {out}")


def fig_robust_vs_flex(sweep):
    """Fig 6: head-to-head vp_robust vs vp vs flexsim across 10 cells."""
    _setup_rc()
    rmse_tab = sweep["rmse_table"]
    Iphs_seen = sorted({float(k.split("|")[1]) for k in rmse_tab.keys()})

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    method_plot = [
        ("vp", "#ff9896", "VP-SIM (baseline)", "-", "o", 1.8, 6, 2),
        ("flexsim", "#7f7f7f", "FlexSIM", "--", "s", 1.6, 6, 2),
        ("vp_robust", "#d62728", "VP-SIM Robust (A1+A2, ours)", "-", "D", 2.6, 8, 4),
    ]
    for ax, c in zip(axes, [0.6, 0.9]):
        for m, color, label, ls, marker, lw, ms, z in method_plot:
            xs, ys = [], []
            for I in Iphs_seen:
                key = f"{m}|{I}|{float(c)}"
                if key in rmse_tab:
                    xs.append(float(I))
                    ys.append(float(rmse_tab[key]["rmse_overall"]))
            if xs:
                ax.loglog(xs, ys, ls, color=color, label=label, marker=marker,
                          linewidth=lw, markersize=ms, zorder=z)
        ax.set_xlabel(r"Photons per pixel  $I_{\mathrm{ph}}$")
        ax.set_title(f"contrast  $c_d = {c}$")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel(r"RMSE  $\|\hat{\mathbf{p}} - \mathbf{p}\|$  (pixels)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig6_vprobust_vs_flexsim.png")
    plt.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def fig_win_matrix(sweep):
    """Fig 7: 5x2 grid showing vp_robust's ratio of improvement vs FlexSIM and VP baseline."""
    _setup_rc()
    rmse_tab = sweep["rmse_table"]
    Iphs = [100.0, 300.0, 1000.0, 3000.0, 10000.0]
    cs = [0.6, 0.9]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for ax, (cmp_method, ref_title) in zip(
        axes,
        [("vp", "VP baseline"), ("flexsim", "FlexSIM")],
    ):
        M = np.zeros((len(cs), len(Iphs)))
        for i, c in enumerate(cs):
            for j, I in enumerate(Iphs):
                k_r = f"vp_robust|{I}|{c}"
                k_o = f"{cmp_method}|{I}|{c}"
                if k_r in rmse_tab and k_o in rmse_tab:
                    M[i, j] = rmse_tab[k_o]["rmse_overall"] / rmse_tab[k_r]["rmse_overall"]
        im = ax.imshow(M, cmap="RdBu_r", vmin=0.5, vmax=2.0, aspect="auto")
        for i in range(len(cs)):
            for j in range(len(Iphs)):
                txt = f"{M[i,j]:.2f}x" if M[i,j] > 0 else "N/A"
                col = "white" if (M[i,j] > 1.6 or M[i,j] < 0.7) else "black"
                ax.text(j, i, txt, ha="center", va="center",
                        color=col, fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(Iphs)))
        ax.set_xticklabels([f"{int(I)}" for I in Iphs])
        ax.set_yticks(range(len(cs)))
        ax.set_yticklabels([f"c={c}" for c in cs])
        ax.set_xlabel(r"$I_{\mathrm{ph}}$")
        ax.set_title(f"RMSE({ref_title}) / RMSE(VP Robust)")
    plt.colorbar(im, ax=axes[-1], fraction=0.04, label="improvement ratio")
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig7_win_matrix.png")
    plt.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def main():
    print("Loading data...")
    sweep = _load_sweep()
    abl = _load_ablation()

    print("\nGenerating figures:")
    fig_headline_rmse_with_crb(sweep)
    fig_two_panel_rmse(sweep)
    fig_ablation(abl)
    fig_vp_crb_gap(sweep)
    fig_scatter_low_snr(sweep)
    fig_robust_vs_flex(sweep)
    fig_win_matrix(sweep)

    print(f"\nAll figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
