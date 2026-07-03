"""Method × noise HiFi-SIM reconstruction grid figure.

Reads ``runs/hifi/records.json`` (produced by ``scripts/run_hifi_recon.py``)
and arranges the individual HiFi reconstructions as a 2D grid:

    rows = dBW levels (increasing noise, top-to-bottom)
    cols = methods (PCVP first, then classical baselines; legacy EVP/VP keys
           are retained so old JSON record files still render)

Left-most column of each row is the widefield and the noise-free HiFi
reference for context.  Each cell shows the center crop (to highlight
detail) and annotates the wavevector error for that cell's (method, dBW,
seed).

Inputs:  runs/hifi/records.json + runs/hifi/img_npz/*.npz
Outputs: figures/hifi_grid_seed<S>.png and .pdf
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


def _setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "figure.dpi": 110,
    })


def _load_img(npz_path: str) -> np.ndarray:
    data = np.load(os.path.join(_ROOT, npz_path))
    return np.asarray(data["img"], dtype=np.float32)


def _crop_center(img: np.ndarray, frac: float = 0.6) -> np.ndarray:
    H, W = img.shape
    hh = int(H * frac / 2); ww = int(W * frac / 2)
    cy, cx = H // 2, W // 2
    return img[cy - hh:cy + hh, cx - ww:cx + ww]


def make_grid(records_json: str, out_png: str, out_pdf: str | None = None,
              seed: int = 0, crop_frac: float = 0.55) -> None:
    with open(records_json, "r") as f:
        payload = json.load(f)
    all_records: List[Dict[str, Any]] = payload["records"]
    records = [r for r in all_records if r["seed"] == seed and r["status"] == "ok"]

    # Which (methods, dBWs) are actually present?
    methods = [m for m in _METHOD_ORDER if any(r["method"] == m for r in records)]
    dBWs = sorted({int(r["dBW"]) for r in records})
    if not methods or not dBWs:
        raise RuntimeError(f"no records for seed={seed}")

    # Also load the two context columns for this seed.
    ref_rec_path = os.path.join("runs", "hifi", "img_npz",
                                 f"{seed}_noisefree_REF.npz")
    wf_rec_path  = os.path.join("runs", "hifi", "img_npz",
                                 f"{seed}_widefield.npz")
    has_ref = os.path.isfile(os.path.join(_ROOT, ref_rec_path))
    has_wf  = os.path.isfile(os.path.join(_ROOT, wf_rec_path))

    _setup_rc()
    n_cols = len(methods) + (1 if has_wf else 0) + (1 if has_ref else 0)
    n_rows = len(dBWs)

    cell = 2.4   # inches per cell (bigger so detail is visible)
    fig_w = n_cols * cell + 0.5
    fig_h = n_rows * cell + 0.7

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h),
                              squeeze=False,
                              gridspec_kw=dict(wspace=0.05, hspace=0.08))
    # Column offset for method columns.
    ctx_cols = (1 if has_wf else 0) + (1 if has_ref else 0)

    # Global vmin/vmax from the first method image to make cells directly comparable
    vmin, vmax = 0.0, 255.0

    # Header row indices (method names) set on top row
    for ci, m in enumerate(methods):
        axes[0, ctx_cols + ci].set_title(_METHOD_LABEL[m], fontsize=8)
    if has_wf:
        axes[0, 0].set_title("Widefield\n(noise-free)", fontsize=8)
    if has_ref:
        axes[0, 1 if has_wf else 0].set_title("HiFi ref\n(q_true, noise-free)",
                                                fontsize=8)

    # Per-row dBW label on leftmost axis
    for ri, dBW in enumerate(dBWs):
        axes[ri, 0].set_ylabel(f"dBW = {dBW}", fontsize=9, rotation=0,
                                labelpad=35, ha="right", va="center")

    # Fill context columns (same for every row, but show on each to be clear)
    wf_img = _load_img(wf_rec_path) if has_wf else None
    ref_img = _load_img(ref_rec_path) if has_ref else None

    for ri in range(n_rows):
        if has_wf:
            axes[ri, 0].imshow(_crop_center(wf_img, crop_frac),
                                cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        if has_ref:
            axes[ri, 1 if has_wf else 0].imshow(_crop_center(ref_img, crop_frac),
                                                   cmap="gray", vmin=0, vmax=255,
                                                   interpolation="nearest")

    # Fill method cells
    records_by_cell = {(r["method"], int(r["dBW"])): r for r in records}
    for ri, dBW in enumerate(dBWs):
        for ci, m in enumerate(methods):
            ax = axes[ri, ctx_cols + ci]
            rec = records_by_cell.get((m, dBW))
            if rec is None:
                ax.set_facecolor("0.9")
                ax.text(0.5, 0.5, "—", transform=ax.transAxes,
                        ha="center", va="center", fontsize=14, color="0.3")
            else:
                img = _load_img(rec["npz"])
                ax.imshow(_crop_center(img, crop_frac),
                          cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
                # Annotate q error on bottom-left in the image
                qerr = rec.get("q_err_mean_pix", float("nan"))
                ax.text(0.02, 0.02,
                        f"|Δq|={qerr:.3f} px" if np.isfinite(qerr) else "—",
                        transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=7, color="w",
                        bbox=dict(boxstyle="round,pad=0.15",
                                  facecolor="black", alpha=0.55, linewidth=0))

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)

    fig.suptitle(
        f"HiFi-SIM reconstruction quality vs. parameter-estimation method  "
        f"|  seed={seed}, 256x256 microtubules, NA 0.8, λ 525 nm",
        fontsize=10, y=0.995,
    )
    fig.tight_layout(rect=(0.015, 0, 1, 0.975))

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    if out_pdf:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")
    if out_pdf:
        print(f"wrote {out_pdf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(_ROOT, "runs", "hifi", "records.json"))
    ap.add_argument("--out-dir", default=os.path.join(_ROOT, "figures"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop-frac", type=float, default=0.55)
    args = ap.parse_args()
    seed_tag = f"seed{args.seed}"
    make_grid(args.json,
              os.path.join(args.out_dir, f"hifi_grid_{seed_tag}.png"),
              os.path.join(args.out_dir, f"hifi_grid_{seed_tag}.pdf"),
              seed=args.seed, crop_frac=args.crop_frac)


if __name__ == "__main__":
    main()
