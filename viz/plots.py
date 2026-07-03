"""Publication-quality plotting primitives (matplotlib only)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _setup_rc():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "figure.dpi": 130,
    })


_METHOD_COLORS = {
    "vp":               "#ff9896",   # light red (baseline VP)
    "vp_robust":        "#d62728",   # deep red (ours, A1+A2)
    "vp_multipeak":     "#e377c2",
    "vp_joint":         "#c5b0d5",
    "pca":              "#1f77b4",
    "cor":              "#2ca02c",
    "pop":              "#ff7f0e",
    "acr":              "#9467bd",
    "irt":              "#8c564b",
    "dcor":             "#17becf",
    "flexsim":          "#7f7f7f",
    "fairsim":          "#bcbd22",
}
_METHOD_LABEL = {
    "vp": "VP-SIM (baseline)",
    "vp_robust": "VP-SIM Robust (A1+A2, ours)",
    "vp_multipeak": "VP-SIM +A1 (multi-peak)",
    "vp_joint": "VP-SIM +A2 (joint 120\u00b0)",
    "pca": "PCA-SIM",
    "cor": "COR",
    "pop": "POP",
    "acr": "ACR",
    "irt": "IRT",
    "dcor": "dCOR-SIM",
    "flexsim": "FlexSIM",
    "fairsim": "fairSIM",
}


def plot_rmse_vs_photons(sweep: Dict[str, Any], out_path: str,
                          contrast: float = 0.9,
                          include_crb: bool = True) -> None:
    """RMSE (pix) vs I_ph (log-log). One curve per method + CRB reference."""
    _setup_rc()
    rmse_tab = sweep["rmse_table"]
    crb_tab = sweep.get("crb_table", {})
    # Exclude the non-standard augmented variants (pop+refine, acr+refine, irt+refine)
    # — they collapse onto FlexSIM/dCOR and would clutter the figure.
    _excluded: set[str] = set()
    methods = sorted({k.split("|")[0] for k in rmse_tab.keys()
                      if "+refine" not in k.split("|")[0]
                      and k.split("|")[0] not in _excluded})
    Iphs_seen = sorted({float(k.split("|")[1]) for k in rmse_tab.keys()})

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    for m in methods:
        xs, ys, es = [], [], []
        for I in Iphs_seen:
            key = f"{m}|{I}|{float(contrast)}"
            if key not in rmse_tab:
                continue
            xs.append(float(I))
            ys.append(float(rmse_tab[key]["rmse_overall"]))
            es.append(float(np.mean(rmse_tab[key]["std_per_dir"])))
        if not xs:
            continue
        xs = np.asarray(xs); ys = np.asarray(ys); es = np.asarray(es)
        is_ours = m in ("vp_robust",)
        ax.loglog(xs, ys, "o-", color=_METHOD_COLORS.get(m, "#555"),
                  label=_METHOD_LABEL.get(m, m),
                  linewidth=2.4 if is_ours else (1.8 if m == "vp" else 1.3),
                  markersize=7 if is_ours else 5,
                  zorder=4 if is_ours else (3 if m == "vp" else 2))
    if include_crb and crb_tab:
        xs, ys = [], []
        for I in Iphs_seen:
            key = f"{float(I)}|{float(contrast)}"
            if key in crb_tab:
                crb = crb_tab[key]
                norm = np.asarray(crb["crb_norm_pix"], dtype=np.float64)
                xs.append(float(I))
                ys.append(float(np.mean(norm)))
        if xs:
            ax.loglog(xs, ys, "k--", label="CRB (Poisson)", linewidth=1.4, zorder=1)
    ax.set_xlabel(r"Photons per pixel $I_{\mathrm{ph}}$")
    ax.set_ylabel(r"$\|\hat q - q\|$  RMSE (pixels)")
    ax.set_title(f"Wave-vector RMSE vs photon flux (contrast={contrast})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, loc="lower left", ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(abl: Dict[str, Any], out_path: str) -> None:
    """Ablation: RMSE vs I_ph for each configuration."""
    _setup_rc()
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    cmap = plt.get_cmap("tab10")
    for i, (cfg_name, by_I) in enumerate(abl.items()):
        Iphs = sorted(by_I.keys())
        ys = [by_I[I]["rmse_overall"] for I in Iphs]
        ax.loglog(Iphs, ys, "o-", color=cmap(i),
                  label=cfg_name.replace("_", " "),
                  linewidth=2.2 if cfg_name == "full" else 1.3,
                  zorder=3 if cfg_name == "full" else 2)
    ax.set_xlabel(r"Photons per pixel $I_{\mathrm{ph}}$")
    ax.set_ylabel(r"RMSE (pixels)")
    ax.set_title("VP-SIM ablation")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_q_scatter(records: Sequence[Dict[str, Any]], out_path: str,
                    Iph: float, contrast: float = 0.9) -> None:
    """Scatter of (q_est - q_true) per direction per method at a single (Iph, c)."""
    _setup_rc()
    sub = [r for r in records if float(r["Iph"]) == float(Iph)
            and float(r["contrast"]) == float(contrast)]
    methods = sorted({r["method"] for r in sub})
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for m in methods:
        rs = [r for r in sub if r["method"] == m]
        dys = []; dxs = []
        for r in rs:
            qT = np.asarray(r["q_true"]); qE = np.asarray(r["q_est"])
            d = qE - qT
            dys.extend(d[:, 0].tolist()); dxs.extend(d[:, 1].tolist())
        ax.scatter(dxs, dys, alpha=0.6, s=30, color=_METHOD_COLORS.get(m, "#555"),
                   label=_METHOD_LABEL.get(m, m),
                   edgecolor="k" if m == "vp" else "none")
    ax.axhline(0, color="k", linewidth=0.5); ax.axvline(0, color="k", linewidth=0.5)
    ax.set_xlabel(r"$\hat q_x - q_x$ (pix)")
    ax.set_ylabel(r"$\hat q_y - q_y$ (pix)")
    ax.set_title(f"Estimation error scatter ($I_{{ph}}$={Iph:.0f}, c={contrast})")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, loc="best", ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_reconstruction_comparison(wf: np.ndarray, recs: Dict[str, np.ndarray],
                                    gt: Optional[np.ndarray], out_path: str) -> None:
    """Side-by-side display of wide-field, per-method SIM reconstructions, GT."""
    _setup_rc()
    imgs = [("Wide-field", wf)] + list(recs.items())
    if gt is not None:
        imgs.append(("Ground truth", gt))
    n = len(imgs)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.8))
    if n == 1:
        axes = [axes]
    for ax, (title, img) in zip(axes, imgs):
        a = np.asarray(img, dtype=np.float64)
        vmin, vmax = np.percentile(a, [1, 99])
        ax.imshow(a, cmap="hot", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
