"""Side-by-side comparison: HiFi-SIM vs CORA-Recon on the same noise-free
microtubule stack.

Both reconstructors are imported as independent modules and invoked on the
same input — no code mixing.

Outputs (under ``figures/recon_compare/``):
    panel_clean.png        GT / Widefield / HiFi-clean / CORA-clean
    panel_noisy.png        Same panel with WGN dBW=16 and dBW=30
    metrics.json           per-method FRC, NRMSE-vs-GT, etc.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack
from vpsim.hifi_reconstruction import hifi_reconstruct
from vpsim.cora_recon import cora_reconstruct


PEAK = 255.0
OUT_DIR = os.path.join(_ROOT, "figures", "recon_compare")


def q_true_from_meta(meta) -> np.ndarray:
    H = int(meta["H"]); W = int(meta["W"]); dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k * np.sin(th) * H * dx, k * np.cos(th) * W * dx], axis=-1)


def wgn(shape, dBW, rng):
    sigma = 10.0 ** (float(dBW) / 20.0)
    return rng.normal(0.0, sigma, size=shape).astype(np.float64)


def frc_annulus(a, b, r_lo, r_hi):
    A = np.fft.fftshift(np.fft.fft2(a))
    B = np.fft.fftshift(np.fft.fft2(b))
    H, W = A.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = (rr >= r_lo) & (rr < r_hi)
    if not np.any(mask):
        return float("nan")
    av = A[mask]; bv = B[mask]
    num = float(np.real(np.sum(av * np.conj(bv))))
    den = float(np.sqrt(np.sum(np.abs(av) ** 2) * np.sum(np.abs(bv) ** 2)) + 1e-30)
    return num / den


def render_panel(panels, out_path, suptitle=None):
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.7))
    if n == 1:
        axes = [axes]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97 if suptitle else 1))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    p = SimParams(
        H=256, W=256, dx=135e-9,
        lambda_ex=525e-9, lambda_em=525e-9,
        NA_illum=0.8, NA_det=0.8, eta=0.85,
        n_angles=3, n_phases=3,
        Iph=5000.0, contrast=0.9,
        phantom="microtubules",
        add_poisson=False, background=0.0, obj_seed=0,
    )
    print(">> generating noise-free microtubule stack ...")
    stack_clean, meta, *rest = simulate_stack(p)
    obj_gt = np.real(np.asarray(rest[-1])).astype(np.float64)
    peak0 = float(np.max(np.abs(stack_clean)))
    stack_n = stack_clean * (PEAK / peak0)
    q_true = q_true_from_meta(meta)
    print(f"   q_true (qy, qx) =\n{q_true}")

    obj_2x = np.kron(obj_gt, np.ones((2, 2)))
    wf = np.mean(stack_n.reshape(9, meta["H"], meta["W"]), axis=0)
    wf_2x = np.kron(wf, np.ones((2, 2)))

    # ----- Noise-free reconstructions
    print(">> running HiFi-SIM (noise-free) ...")
    hifi_clean = hifi_reconstruct(stack_n, meta, q_true)
    print(f"   HiFi:  shape={hifi_clean.shape}, max={hifi_clean.max():.1f}, mean={hifi_clean.mean():.2f}")
    print(">> running CORA-Recon (noise-free) ...")
    cora_clean = cora_reconstruct(stack_n, meta, q_true)
    print(f"   CORA:  shape={cora_clean.shape}, max={cora_clean.max():.1f}, mean={cora_clean.mean():.2f}")

    render_panel(
        [
            ("Object GT (kron 2x)", obj_2x),
            ("Widefield (kron 2x)", wf_2x),
            ("HiFi-SIM (clean)",     hifi_clean),
            ("CORA-Recon (clean)",   cora_clean),
        ],
        os.path.join(OUT_DIR, "panel_clean.png"),
        suptitle="Noise-free SIM reconstruction: HiFi-SIM vs CORA-Recon  |  microtubules, 256x256",
    )

    # ----- Noisy
    metrics = {"q_true": q_true.tolist()}
    noisy_panels = []
    for dBW in (16, 30):
        rng = np.random.default_rng(42 + dBW)
        stack_noisy = stack_n + wgn(stack_n.shape, dBW, rng)
        print(f">> WGN dBW={dBW}: HiFi + CORA ...")
        hifi_n = hifi_reconstruct(stack_noisy, meta, q_true)
        cora_n = cora_reconstruct(stack_noisy, meta, q_true)
        frc_h = frc_annulus(hifi_n, hifi_clean, 60, 90)
        frc_c = frc_annulus(cora_n, cora_clean, 60, 90)
        metrics[f"frc_hifi_dBW{dBW}"] = float(frc_h)
        metrics[f"frc_cora_dBW{dBW}"] = float(frc_c)
        print(f"   FRC vs clean (r=60..90):  HiFi={frc_h:.3f},  CORA={frc_c:.3f}")
        noisy_panels.append((f"HiFi dBW={dBW} (FRC={frc_h:.3f})", hifi_n))
        noisy_panels.append((f"CORA dBW={dBW} (FRC={frc_c:.3f})", cora_n))

    render_panel(
        noisy_panels,
        os.path.join(OUT_DIR, "panel_noisy.png"),
        suptitle="Noisy SIM reconstruction: HiFi-SIM vs CORA-Recon  |  microtubules, 256x256",
    )

    # ----- Combined 2x4 panel
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    cells = [
        (axes[0, 0], "Object GT", obj_2x),
        (axes[0, 1], "Widefield", wf_2x),
        (axes[0, 2], "HiFi-SIM (clean)", hifi_clean),
        (axes[0, 3], "CORA-Recon (clean)", cora_clean),
        (axes[1, 0], f"HiFi dBW=16 (FRC={metrics['frc_hifi_dBW16']:.3f})", noisy_panels[0][1]),
        (axes[1, 1], f"CORA dBW=16 (FRC={metrics['frc_cora_dBW16']:.3f})", noisy_panels[1][1]),
        (axes[1, 2], f"HiFi dBW=30 (FRC={metrics['frc_hifi_dBW30']:.3f})", noisy_panels[2][1]),
        (axes[1, 3], f"CORA dBW=30 (FRC={metrics['frc_cora_dBW30']:.3f})", noisy_panels[3][1]),
    ]
    for ax, title, img in cells:
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("HiFi-SIM vs CORA-Recon  |  noise-free microtubules + WGN dBW 16/30", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_combined = os.path.join(OUT_DIR, "panel_combined.png")
    fig.savefig(out_combined, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_combined}")

    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nAll outputs in:", OUT_DIR)


if __name__ == "__main__":
    main()
