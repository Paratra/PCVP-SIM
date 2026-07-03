"""HiFi-SIM vs CORA-Recon paired-row grid figure.

For each (seed), produces a figure with:
    rows = (HiFi at dBW_0, CORA at dBW_0, HiFi at dBW_1, CORA at dBW_1, ...)
    cols = 11 methods (+ widefield + ref columns at the front)

Reads:
    runs/hifi/records.json    (HiFi reconstructions)
    runs/cora/records.json    (CORA reconstructions)

Outputs:
    figures/recon_grid_seed<S>.png and .pdf
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))


_METHOD_ORDER = [
    # --- Sub-pixel q estimators ---
    "pcvp",
    "flexsim", "fairsim", "pca", "cor",
    # --- Integer-pixel / phase estimators ---
    "pop", "acr", "irt",
    # ---- legacy / disabled methods kept so old JSON records still render ----
    "vp_ev", "vp_ev_free", "vp",
    "dcor",
]
_METHOD_LABEL = {
    # active sub-pixel q estimators
    "pcvp":       "PCVP\n(ours)",
    "pca":        "PCA-SIM",
    "cor":        "COR",
    "fairsim":    "fairSIM",
    "flexsim":    "FlexSIM",
    # active integer-pixel / phase estimators
    "pop":        "POP",
    "acr":        "ACR",
    "irt":        "IRT",
    # legacy / disabled labels
    "vp_ev":      "EVP-SIM\n(legacy)",
    "vp_ev_free": "PCVP\n(legacy key)",
    "vp":         "VP (legacy)",
    "dcor":       "dCOR-SIM",
}


def _setup_rc():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "figure.dpi": 110,
    })


def _load_img(rel_path):
    return np.asarray(np.load(os.path.join(_ROOT, rel_path))["img"], dtype=np.float32)


def _crop_center(img, frac=0.55):
    H, W = img.shape
    hh = int(H * frac / 2); ww = int(W * frac / 2)
    cy, cx = H // 2, W // 2
    return img[cy - hh:cy + hh, cx - ww:cx + ww]


def make_grid(seed=0, crop_frac=0.55):
    hifi_json = os.path.join(_ROOT, "runs", "hifi", "records.json")
    cora_json = os.path.join(_ROOT, "runs", "cora", "records.json")
    if not os.path.isfile(cora_json):
        print(f"ERROR: {cora_json} not found. Run run_cora_from_hifi_records.py first.")
        sys.exit(1)
    with open(hifi_json, "r") as f:
        hifi_payload = json.load(f)
    with open(cora_json, "r") as f:
        cora_payload = json.load(f)
    hifi_recs = [r for r in hifi_payload["records"]
                 if r["seed"] == seed and r["status"] == "ok"]
    cora_recs = [r for r in cora_payload["records"]
                 if r["seed"] == seed and r["status"] == "ok"]
    if not hifi_recs or not cora_recs:
        raise RuntimeError(f"no records for seed={seed}")

    methods = [m for m in _METHOD_ORDER if any(r["method"] == m for r in hifi_recs)]
    dBWs = sorted({int(r["dBW"]) for r in hifi_recs})
    hifi_by_cell = {(r["method"], int(r["dBW"])): r for r in hifi_recs}
    cora_by_cell = {(r["method"], int(r["dBW"])): r for r in cora_recs}

    wf_path  = os.path.join("runs", "hifi", "img_npz", f"{seed}_widefield.npz")
    hifi_ref = os.path.join("runs", "hifi", "img_npz", f"{seed}_noisefree_REF.npz")
    cora_ref = os.path.join("runs", "cora", "img_npz", f"{seed}_noisefree_REF.npz")
    has_wf       = os.path.isfile(os.path.join(_ROOT, wf_path))
    has_hifi_ref = os.path.isfile(os.path.join(_ROOT, hifi_ref))
    has_cora_ref = os.path.isfile(os.path.join(_ROOT, cora_ref))
    ctx_cols = (1 if has_wf else 0) + (1 if has_hifi_ref else 0)

    _setup_rc()
    n_rows = 2 * len(dBWs)             # HiFi row + CORA row per dBW
    n_cols = ctx_cols + len(methods)

    cell = 2.4
    fig_w = n_cols * cell + 0.5
    fig_h = n_rows * cell + 0.7
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h),
                              squeeze=False,
                              gridspec_kw=dict(wspace=0.05, hspace=0.10))

    # Header row: method names on top row; widefield/ref labels
    for ci, m in enumerate(methods):
        axes[0, ctx_cols + ci].set_title(_METHOD_LABEL[m], fontsize=8)
    if has_wf:
        axes[0, 0].set_title("Widefield\n(noise-free)", fontsize=8)
    if has_hifi_ref:
        axes[0, 1 if has_wf else 0].set_title("Reference\n(q_true, noise-free)", fontsize=8)

    wf_img = _load_img(wf_path) if has_wf else None
    hifi_ref_img = _load_img(hifi_ref) if has_hifi_ref else None
    cora_ref_img = _load_img(cora_ref) if has_cora_ref else None

    # Per-row labels: alternate HiFi / CORA at each dBW
    for ri_pair, dBW in enumerate(dBWs):
        for which_offset, which_label in enumerate(["HiFi", "CORA"]):
            ri = 2 * ri_pair + which_offset
            axes[ri, 0].set_ylabel(f"dBW = {dBW}\n{which_label}",
                                    fontsize=9, rotation=0,
                                    labelpad=42, ha="right", va="center")
            # Context columns (widefield + reference)
            if has_wf:
                axes[ri, 0].imshow(_crop_center(wf_img, crop_frac),
                                   cmap="gray", vmin=0, vmax=255,
                                   interpolation="nearest")
            if has_hifi_ref:
                ref_img = hifi_ref_img if which_label == "HiFi" else (cora_ref_img if cora_ref_img is not None else hifi_ref_img)
                axes[ri, 1 if has_wf else 0].imshow(_crop_center(ref_img, crop_frac),
                                                       cmap="gray", vmin=0, vmax=255,
                                                       interpolation="nearest")

    # Method cells
    for ri_pair, dBW in enumerate(dBWs):
        for ci, m in enumerate(methods):
            for which_offset, (which_label, by_cell) in enumerate(
                [("HiFi", hifi_by_cell), ("CORA", cora_by_cell)]
            ):
                ri = 2 * ri_pair + which_offset
                ax = axes[ri, ctx_cols + ci]
                rec = by_cell.get((m, dBW))
                if rec is None:
                    ax.set_facecolor("0.9")
                    ax.text(0.5, 0.5, "—", transform=ax.transAxes,
                            ha="center", va="center", fontsize=14, color="0.3")
                else:
                    img = _load_img(rec["npz"])
                    ax.imshow(_crop_center(img, crop_frac),
                              cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                    qerr = rec.get("q_err_mean_pix", float("nan"))
                    if qerr is not None and np.isfinite(qerr):
                        ax.text(0.02, 0.02, f"|Δq|={qerr:.3f} px",
                                transform=ax.transAxes, ha="left", va="bottom",
                                fontsize=7, color="w",
                                bbox=dict(boxstyle="round,pad=0.15",
                                          facecolor="black", alpha=0.55, linewidth=0))

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)

    fig.suptitle(
        f"SIM reconstruction quality: HiFi-SIM vs CORA-Recon (paired rows)  "
        f"|  seed={seed}, 256x256 microtubules",
        fontsize=10, y=0.995,
    )
    fig.tight_layout(rect=(0.020, 0, 1, 0.975))

    out_png = os.path.join(_ROOT, "figures", f"recon_grid_seed{seed}.png")
    out_pdf = os.path.join(_ROOT, "figures", f"recon_grid_seed{seed}.pdf")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")
    print(f"wrote {out_pdf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop-frac", type=float, default=0.55)
    args = ap.parse_args()
    make_grid(seed=args.seed, crop_frac=args.crop_frac)


if __name__ == "__main__":
    main()
