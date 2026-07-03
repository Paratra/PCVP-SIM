"""Pinpoint where Python sub_optimization diverges from MATLAB on direction 1.
"""
import os, sys
import numpy as np
from scipy.io import loadmat

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from baselines.matlab_ports import (
    fft2d, separate_bands, common_region,
)
from vpsim.hifi_reconstruction import _build_hifi_otf_provider


def diff(py, mlb, label):
    py = np.asarray(py); mlb = np.asarray(mlb)
    if py.shape != mlb.shape:
        print(f"  [{label:18s}] SHAPE MISMATCH py={py.shape} mlb={mlb.shape}")
        return
    if np.iscomplexobj(py) or np.iscomplexobj(mlb):
        a = np.concatenate([py.real.ravel(), py.imag.ravel()])
        b = np.concatenate([mlb.real.ravel(), mlb.imag.ravel()])
        r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
        d = py - mlb
        max_a = float(np.max(np.abs(d)))
        rel = max_a / max(float(np.max(np.abs(mlb))), 1e-12)
        print(f"  [{label:18s}] r={r:.6f}  max|diff|={max_a:.4g}  rel={rel:.4g}")
    else:
        a = py.ravel(); b = mlb.ravel()
        r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
        d = py - mlb
        max_a = float(np.max(np.abs(d)))
        rel = max_a / max(float(np.max(np.abs(mlb))), 1e-12)
        print(f"  [{label:18s}] r={r:.6f}  max|diff|={max_a:.4g}  rel={rel:.4g}")


def main():
    audit_stack = os.path.join(_ROOT, "data", "audit", "stack_seed_0.mat")
    mlb = loadmat(os.path.join(_ROOT, "runs", "audit_matlab_subopt_d1.mat"))

    src = loadmat(audit_stack)
    Iraw_hwf = np.asarray(src["Iraw"], dtype=np.float64)
    Iraw = np.transpose(Iraw_hwf, (2, 0, 1))
    Iraw = Iraw * (255.0 / max(Iraw.max(), 1e-9))
    q_true = np.asarray(src["q_true"], dtype=np.float64)
    meta_raw = src["meta"][0, 0]
    meta = dict(
        H=int(np.asarray(meta_raw["H"]).item()),
        W=int(np.asarray(meta_raw["W"]).item()),
        dx=float(np.asarray(meta_raw["dx_nm"]).item()) * 1e-9,
        NA_det=float(np.asarray(meta_raw["NA"]).item()),
        lambda_em=float(np.asarray(meta_raw["lambda_nm"]).item()) * 1e-9,
        n_angles=3, n_phases=3,
    )
    N = meta["H"]
    otf = _build_hifi_otf_provider(meta)

    px = float(np.asarray(mlb["px"]).item())
    py_v = float(np.asarray(mlb["py"]).item())
    print(f"px = {px}, py = {py_v}")
    print(f"q_true[0] = {q_true[0]}")

    # FFT direction 1
    fft_d1 = np.zeros((N, N, 3), dtype=np.complex128)
    for i in range(3):
        fft_d1[:, :, i] = fft2d(Iraw[i])

    # separateBands with phaOff=0, fac=[1,1]
    sep_seed = separate_bands(fft_d1, pha_off=0.0, bands=2, fac=np.array([1.0, 1.0]))
    print("\n--- separateBands(phaOff=0, fac=[1,1]) ---")
    diff(sep_seed, mlb["sep_seed"], "sep_seed")

    # commonRegion
    b0_freq, b1_freq = common_region(
        band0=sep_seed[:, :, 0], band1=sep_seed[:, :, 1],
        bn0=1, bn1=2, otf=otf,
        kx=-px, ky=-py_v, dist=0.15, weight_limit=0.15, divide_by_otf=True,
    )
    print("\n--- commonRegion outputs ---")
    diff(b0_freq, mlb["b0_freq"], "b0_freq")
    diff(b1_freq, mlb["b1_freq"], "b1_freq")

    # ifft to spatial
    b0_sp = np.fft.ifft2(np.fft.fftshift(b0_freq))
    b1_sp = np.fft.ifft2(np.fft.fftshift(b1_freq))
    print("\n--- ifft2(fftshift(.)) ---")
    diff(b0_sp, mlb["b0_sp"], "b0_sp")
    diff(b1_sp, mlb["b1_sp"], "b1_sp")

    # Phase ramp
    h, w = b1_sp.shape
    xg = np.arange(w, dtype=np.float64)[None, :] / float(w)
    yg = np.arange(h, dtype=np.float64)[:, None] / float(h)
    b1s = b1_sp * np.exp(2j * np.pi * (-py_v * yg + (-px) * xg))
    diff(b1s, mlb["b1s"], "b1s")

    # Multiply by conj(b0)
    b1s_conjb0 = b1s * np.conj(b0_sp)
    diff(b1s_conjb0, mlb["b1s_conjb0"], "b1s_conjb0")

    # scal
    scal_py = 1.0 / (np.sum(np.real(b0_sp)**2 + np.imag(b0_sp)**2) + 1e-30)
    scal_mlb = float(np.asarray(mlb["scal"]).item())
    print(f"\n  scal_py  = {scal_py}")
    print(f"  scal_mlb = {scal_mlb}")
    print(f"  diff      = {scal_py - scal_mlb}")

    # corr
    corr_py = np.sum(b1s_conjb0) * scal_py
    corr_mlb = complex(np.asarray(mlb["corr_val"]).item())
    print(f"\n  corr_py  = {corr_py}, |corr|={abs(corr_py):.4f}, angle={np.angle(corr_py):.4f}")
    print(f"  corr_mlb = {corr_mlb}, |corr|={abs(corr_mlb):.4f}, angle={np.angle(corr_mlb):.4f}")
    print(f"  abs diff: {abs(corr_py - corr_mlb)}")


if __name__ == "__main__":
    main()
