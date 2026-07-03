"""Compare Python HiFi reconstruction to MATLAB Hifi_recon (gold standard)
on the same noise-free seed-0 stack.

Reads:
    data/audit/stack_seed_0.mat        -- input stack (also used by MATLAB)
    runs/audit_matlab_hifi.mat         -- MATLAB output (run run_matlab_hifi.m
                                          first)

Renders:
    figures/hifi_sample_check/python_vs_matlab.png    side-by-side panel
    figures/hifi_sample_check/python_vs_matlab_diff.png   pixel-wise diff

Console:
    Pearson correlation, NRMSE, max-abs-diff per (sub_opt = 0, 1).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim.hifi_reconstruction import hifi_reconstruct


def main():
    audit_stack = os.path.join(_ROOT, "data", "audit", "stack_seed_0.mat")
    matlab_out = os.path.join(_ROOT, "runs", "audit_matlab_hifi.mat")

    if not os.path.isfile(matlab_out):
        print(f"ERROR: {matlab_out} not found.\n"
              f"Run MATLAB first:\n"
              f"  >> cd '{os.path.join(_ROOT, 'scripts', 'matlab_audit')}'\n"
              f"  >> run_matlab_hifi")
        sys.exit(1)

    # Load input stack the same way MATLAB does
    src = loadmat(audit_stack)
    Iraw_hwf = np.asarray(src["Iraw"], dtype=np.float64)   # (H, W, 9)
    Iraw = np.transpose(Iraw_hwf, (2, 0, 1))              # (9, H, W)
    Iraw = Iraw * (255.0 / max(Iraw.max(), 1e-9))         # peak-normalise to 255 (matches MATLAB)
    q_true = np.asarray(src["q_true"], dtype=np.float64)
    meta_raw = src["meta"][0, 0] if src["meta"].ndim else src["meta"]
    meta = {
        "H": int(np.asarray(meta_raw["H"]).item()),
        "W": int(np.asarray(meta_raw["W"]).item()),
        "dx": float(np.asarray(meta_raw["dx_nm"]).item()) * 1e-9,
        "NA_det": float(np.asarray(meta_raw["NA"]).item()),
        "lambda_em": float(np.asarray(meta_raw["lambda_nm"]).item()) * 1e-9,
        "n_angles": int(np.asarray(meta_raw["nrDirs"]).item()),
        "n_phases": int(np.asarray(meta_raw["nrPhases"]).item()),
    }
    print(f"input stack: shape={Iraw.shape}, q_true=\n{q_true}")
    print(f"meta: {meta}")

    # MATLAB output
    mlb = loadmat(matlab_out)
    hifi_m0 = np.asarray(mlb["hifi_subopt0"], dtype=np.float64)
    hifi_m1 = np.asarray(mlb["hifi_subopt1"], dtype=np.float64)

    # Python output (twice: sub_opt=False and sub_opt=True)
    print("\n>> Python HiFi (sub_optimization=False) ...")
    hifi_p0 = hifi_reconstruct(Iraw, meta, q_true, sub_optimization=False)
    print("\n>> Python HiFi (sub_optimization=True) ...")
    hifi_p1 = hifi_reconstruct(Iraw, meta, q_true, sub_optimization=True)

    def stats(a, b, label):
        a = a.ravel(); b = b.ravel()
        c = np.corrcoef(a, b)[0, 1]
        rmse = float(np.sqrt(np.mean((a - b) ** 2)))
        nrmse = rmse / max(a.max(), 1e-9)
        max_abs = float(np.max(np.abs(a - b)))
        print(f"  [{label}]  Pearson r = {c:.4f}, RMSE = {rmse:.3f}, "
              f"NRMSE = {nrmse:.4f}, max|diff| = {max_abs:.3f}")
        return c, rmse, nrmse, max_abs

    print("\n--- Python vs MATLAB ---")
    s0 = stats(hifi_p0, hifi_m0, "sub_opt=0")
    s1 = stats(hifi_p1, hifi_m1, "sub_opt=1")

    # Side-by-side panel
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax_row, (mlb_img, py_img, label) in enumerate([
        (hifi_m0, hifi_p0, "sub_opt=0"),
        (hifi_m1, hifi_p1, "sub_opt=1"),
    ]):
        axes[ax_row, 0].imshow(mlb_img, cmap="gray")
        axes[ax_row, 0].set_title(f"MATLAB Hifi_recon  ({label})")
        axes[ax_row, 1].imshow(py_img, cmap="gray")
        axes[ax_row, 1].set_title(f"Python hifi_reconstruct  ({label})")
        diff = py_img - mlb_img
        vlim = float(max(np.abs(diff).max(), 1e-9))
        im = axes[ax_row, 2].imshow(diff, cmap="seismic", vmin=-vlim, vmax=vlim)
        axes[ax_row, 2].set_title(f"Python - MATLAB  ({label}, ±{vlim:.1f})")
        plt.colorbar(im, ax=axes[ax_row, 2], fraction=0.046)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    out_panel = os.path.join(_ROOT, "figures", "hifi_sample_check", "python_vs_matlab.png")
    fig.tight_layout()
    fig.savefig(out_panel, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {out_panel}")

    print("\n--- Verdict ---")
    if s0[0] > 0.99 and s1[0] > 0.99:
        print("  Python ~= MATLAB.  Beading is intrinsic to HiFi at default w1=1.2.")
    elif max(s0[0], s1[0]) > 0.95:
        print("  Python and MATLAB are close but not bit-identical. Investigate diff map.")
    else:
        print("  Python and MATLAB DIFFER. There is a port bug. Investigate.")


if __name__ == "__main__":
    main()
