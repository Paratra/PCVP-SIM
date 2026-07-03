"""Standalone HiFi-SIM reconstruction sanity check.

Generates ONE deterministic microtubule sample, reconstructs it with the
fixed ``vpsim.hifi_reconstruction.hifi_reconstruct`` using ground-truth
wavevectors at multiple noise levels, and saves human-inspectable PNGs +
quantitative metrics so the user can verify the reconstruction is correct.

Outputs (under ``figures/hifi_sample_check/``):
    object_gt.png            ground-truth microtubule object (256x256)
    widefield_clean.png      mean of 9 noise-free frames, 2x upsampled
    raw_frame_0_clean.png    one example raw SIM frame (noise-free)
    hifi_qtrue_clean.png     HiFi @ q_true, noise-free (the gold standard)
    hifi_qtrue_dBW16.png     HiFi @ q_true, low noise
    hifi_qtrue_dBW30.png     HiFi @ q_true, mid-high noise
    panel_overview.png       side-by-side panel of all the above
    metrics.json             mean, max, FRC at r=60-90, etc.

Run:  python scripts/validate_hifi_sample.py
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


PEAK_NORMALISATION = 255.0
OUT_DIR = os.path.join(_ROOT, "figures", "hifi_sample_check")


def wgn(shape, dBW: float, rng) -> np.ndarray:
    sigma = 10.0 ** (float(dBW) / 20.0)
    return rng.normal(0.0, sigma, size=shape).astype(np.float64)


def q_true_from_meta(meta) -> np.ndarray:
    H = int(meta["H"]); W = int(meta["W"]); dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k * np.sin(th) * H * dx, k * np.cos(th) * W * dx], axis=-1)


def save_gray_png(img: np.ndarray, path: str, vmin=None, vmax=None) -> None:
    img = np.asarray(img, dtype=np.float64)
    if vmin is None:
        vmin = float(np.min(img))
    if vmax is None:
        vmax = float(np.max(img))
    rng = max(vmax - vmin, 1e-9)
    a = np.clip(255.0 * (img - vmin) / rng, 0, 255).astype(np.uint8)
    try:
        from PIL import Image
        Image.fromarray(a).save(path)
    except Exception:
        plt.imsave(path, a, cmap="gray")


def fft_radial_correlation(a: np.ndarray, b: np.ndarray, r_lo: int, r_hi: int) -> float:
    """Mean Pearson correlation of |FFT| in an annulus r_lo<=r<r_hi (pixels)."""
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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    p = SimParams(
        H=256, W=256, dx=135e-9,
        lambda_ex=525e-9, lambda_em=525e-9,
        NA_illum=0.8, NA_det=0.8,
        eta=0.85,
        n_angles=3, n_phases=3,
        Iph=5000.0, contrast=0.9,
        phantom="microtubules",
        add_poisson=False, background=0.0,
        obj_seed=0,
    )

    print(">> generating noise-free microtubule stack ...")
    stack_clean, meta, *_rest = simulate_stack(p)
    # simulate_stack returns: stack, meta, P, PSF, OTF, phase_map, pupil_mask, obj
    obj_gt = _rest[-1] if len(_rest) >= 1 else None
    obj_gt = np.real(np.asarray(obj_gt, dtype=np.complex128)).astype(np.float64) if obj_gt is not None else None
    peak = float(np.max(np.abs(stack_clean)))
    stack_scaled = stack_clean * (PEAK_NORMALISATION / peak)
    q_true = q_true_from_meta(meta)
    print(f"   stack shape = {stack_scaled.shape}, peak = {peak:.3f}")
    print(f"   q_true (qy, qx) pixels =\n{q_true}")

    # 1. Object GT (the truth we want to recover, 256x256, upsample 2x for visual parity)
    if obj_gt is not None and isinstance(obj_gt, np.ndarray) and obj_gt.shape == (256, 256):
        save_gray_png(np.kron(obj_gt, np.ones((2, 2))),
                      os.path.join(OUT_DIR, "object_gt.png"))
        print(f"   saved object_gt.png ({obj_gt.shape} -> 2x kron)")

    # 2. Widefield: mean of 9 frames, upsample 2x for size match
    wf = np.mean(stack_scaled.reshape(9, meta["H"], meta["W"]), axis=0)
    wf_up = np.kron(wf, np.ones((2, 2)))
    save_gray_png(wf_up, os.path.join(OUT_DIR, "widefield_clean.png"))

    # 3. One raw frame
    save_gray_png(stack_scaled[0], os.path.join(OUT_DIR, "raw_frame_0_clean.png"))

    # 4. HiFi @ q_true, noise-free
    print(">> running HiFi @ q_true on the NOISE-FREE stack (gold standard) ...")
    hifi_clean = hifi_reconstruct(stack_scaled, meta, q_true)
    print(f"   HiFi shape = {hifi_clean.shape}, "
          f"min = {hifi_clean.min():.2f}, max = {hifi_clean.max():.2f}, "
          f"mean = {hifi_clean.mean():.2f}")
    save_gray_png(hifi_clean, os.path.join(OUT_DIR, "hifi_qtrue_clean.png"))

    # 5. Same but with WGN at 16 dBW (low) and 30 dBW (mid-high)
    metrics = {
        "q_true": q_true.tolist(),
        "hifi_clean_stats": {
            "min": float(hifi_clean.min()), "max": float(hifi_clean.max()),
            "mean": float(hifi_clean.mean()),
        },
    }
    noisy_imgs = {}
    for dBW in (16, 30):
        rng = np.random.default_rng(42 + int(dBW))
        noise = wgn(stack_scaled.shape, dBW, rng)
        stack_noisy = stack_scaled + noise
        print(f">> running HiFi @ q_true with WGN dBW = {dBW} ...")
        rec = hifi_reconstruct(stack_noisy, meta, q_true)
        save_gray_png(rec, os.path.join(OUT_DIR, f"hifi_qtrue_dBW{dBW}.png"))
        # FRC metric: correlation in annulus r=60..90 (super-resolution region in 2N image)
        frc = fft_radial_correlation(rec, hifi_clean, 60, 90)
        metrics[f"frc_r60_90_dBW{dBW}"] = float(frc)
        noisy_imgs[dBW] = rec
        print(f"   FRC(r=60..90) vs clean = {frc:.4f}")

    # 6. A summary panel
    print(">> rendering overview panel ...")
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), gridspec_kw=dict(wspace=0.05, hspace=0.15))
    panels = [
        ("Object GT (256x256, kron 2x)", np.kron(obj_gt, np.ones((2, 2))) if obj_gt is not None else hifi_clean * 0),
        ("Widefield (mean 9 frames, 2x)", wf_up),
        ("Raw SIM frame 0 (noise-free)", np.kron(stack_scaled[0], np.ones((2, 2)))),
        ("HiFi @ q_true, noise-free", hifi_clean),
        (f"HiFi @ q_true, WGN dBW=16  (FRC={metrics['frc_r60_90_dBW16']:.3f})", noisy_imgs[16]),
        (f"HiFi @ q_true, WGN dBW=30  (FRC={metrics['frc_r60_90_dBW30']:.3f})", noisy_imgs[30]),
    ]
    for ax, (title, img) in zip(axes.flat, panels):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("HiFi-SIM reconstruction sanity check  |  microtubules, 256x256, NA 0.8, λ 525 nm",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    panel_path = os.path.join(OUT_DIR, "panel_overview.png")
    fig.savefig(panel_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"   saved {panel_path}")

    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nAll outputs in:", OUT_DIR)
    for fn in sorted(os.listdir(OUT_DIR)):
        full = os.path.join(OUT_DIR, fn)
        sz = os.path.getsize(full)
        print(f"   {fn:30s}  {sz/1024:.1f} kB")


if __name__ == "__main__":
    main()
