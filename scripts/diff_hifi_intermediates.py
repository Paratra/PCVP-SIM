"""Step-by-step comparison of Python HiFi internals vs MATLAB Hifi_recon
internals (dumped by scripts/matlab_audit/dump_hifi_intermediates.m).

For each named intermediate (FFT, sep_d{1..3}, shifted_d{1..3}, fine_d{1..3},
fine, otfHiFi, wDenom_w1/w2, apo, Wk1/Wk2, mask, fftInitial, fftFinal, hifi),
report:
    - Pearson correlation (real and complex magnitude)
    - max-abs-diff
    - relative max-abs-diff (vs MATLAB max-abs)

The earliest stage where divergence becomes large is where the bug lives.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.io import loadmat

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from baselines.matlab_ports import (
    fft2d, separate_bands, common_region, place_freq, otf_to_vector,
    sim_otf_provider,
)
from vpsim.hifi_reconstruction import (
    _build_hifi_otf_provider, _n_fourier_shift, _apodize_gauss, _write_apo_vector,
    _wiener_filter_W1, _wiener_filter_W2,
)


def metrics(py: np.ndarray, mlb: np.ndarray, label: str) -> None:
    py = np.asarray(py)
    mlb = np.asarray(mlb)
    if py.shape != mlb.shape:
        print(f"  [{label}] SHAPE MISMATCH: python {py.shape} vs matlab {mlb.shape}")
        return
    if np.iscomplexobj(py) or np.iscomplexobj(mlb):
        py_a = py.ravel(); mlb_a = mlb.ravel()
        # Pearson on stacked real/imag
        a = np.concatenate([py_a.real, py_a.imag])
        b = np.concatenate([mlb_a.real, mlb_a.imag])
        if a.std() > 0 and b.std() > 0:
            r = float(np.corrcoef(a, b)[0, 1])
        else:
            r = float("nan")
        diff = py - mlb
        max_abs = float(np.max(np.abs(diff)))
        rel = max_abs / max(float(np.max(np.abs(mlb))), 1e-12)
        # also magnitude correlation
        mag_r = float(np.corrcoef(np.abs(py).ravel(), np.abs(mlb).ravel())[0, 1])
        print(f"  [{label:24s}] r_complex={r:.4f}  r_mag={mag_r:.4f}  "
              f"max|diff|={max_abs:.4g}  rel={rel:.4f}")
    else:
        py_a = py.ravel(); mlb_a = mlb.ravel()
        if py_a.std() > 0 and mlb_a.std() > 0:
            r = float(np.corrcoef(py_a, mlb_a)[0, 1])
        else:
            r = float("nan")
        diff = py - mlb
        max_abs = float(np.max(np.abs(diff)))
        rel = max_abs / max(float(np.max(np.abs(mlb))), 1e-12)
        print(f"  [{label:24s}] r={r:.4f}  max|diff|={max_abs:.4g}  rel={rel:.4f}")


def main():
    audit_stack = os.path.join(_ROOT, "data", "audit", "stack_seed_0.mat")
    matlab_int = os.path.join(_ROOT, "runs", "audit_matlab_hifi_intermediates.mat")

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

    mlb = loadmat(matlab_int)
    print("MATLAB intermediates loaded:")
    for k in sorted(mlb.keys()):
        if k.startswith("__"): continue
        v = mlb[k]
        if hasattr(v, "shape"):
            print(f"  {k}: shape={v.shape}, dtype={v.dtype}")

    N = meta["H"]
    otf = _build_hifi_otf_provider(meta)

    # -------- Step 1: FFT of raw frames --------
    print("\n--- Step 1: FFT of raw frames ---")
    py_fft = np.zeros((N, N, 9), dtype=np.complex128)
    for i in range(9):
        py_fft[:, :, i] = fft2d(Iraw[i])
    metrics(py_fft, mlb["IIrawFFT"], "IIrawFFT")

    # -------- Step 2: per-direction sub_opt + separateBands --------
    print("\n--- Step 2: sub_optimization phaOff & modul ---")
    pha_off = np.zeros(3); modul = np.ones(3)
    sep_py = [None, None, None]
    for d in range(3):
        qy, qx = float(q_true[d, 0]), float(q_true[d, 1])
        px, py = qx, qy
        dir_block = py_fft[:, :, d*3:(d+1)*3]
        fac = np.array([1.0, 1.0])
        sep_seed = separate_bands(dir_block, pha_off=pha_off[d], bands=2, fac=fac)
        b0, b1 = common_region(
            band0=sep_seed[:, :, 0], band1=sep_seed[:, :, 1],
            bn0=1, bn1=2, otf=otf,
            kx=-px, ky=-py, dist=0.15, weight_limit=0.15, divide_by_otf=True,
        )
        b0_sp = np.fft.ifft2(np.fft.fftshift(b0))
        b1_sp = np.fft.ifft2(np.fft.fftshift(b1))
        scal = 1.0 / (np.sum(np.real(b0_sp)**2 + np.imag(b0_sp)**2) + 1e-30)
        h, w = b1_sp.shape
        xg = np.arange(w, dtype=np.float64)[None, :] / float(w)
        yg = np.arange(h, dtype=np.float64)[:, None] / float(h)
        b1s = b1_sp * np.exp(2j*np.pi*(-py*yg + (-px)*xg))
        b1s = b1s * np.conj(b0_sp)
        corr = np.sum(b1s) * scal
        pha_off[d] = pha_off[d] - float(np.angle(corr))
        m = float(np.abs(corr))
        if m < 0.35: m = 0.7
        modul[d] = m

        # final separateBands using recovered values
        fac2 = np.array([1.0, modul[d]])
        sep = separate_bands(dir_block, pha_off=pha_off[d], bands=2, fac=fac2)
        sep_py[d] = sep

    pha_mlb = np.asarray(mlb["par_pha_after"]).ravel()
    mod_mlb = np.asarray(mlb["par_modul_after"]).ravel()
    print(f"  Python phaOff   : {pha_off}")
    print(f"  MATLAB phaOff   : {pha_mlb}")
    print(f"  Python modul    : {modul}")
    print(f"  MATLAB modul    : {mod_mlb}")
    print(f"  phaOff diff     : {pha_off - pha_mlb}")

    # -------- Step 3: separateBands output (final) --------
    print("\n--- Step 3: separateBands output ---")
    for d in range(3):
        metrics(sep_py[d], mlb[f"sep_d{d+1}"], f"sep_d{d+1}")

    # -------- Step 4: place_freq + NfourierShift --------
    print("\n--- Step 4: shifted_d (placeFreq + NfourierShift) ---")
    shifted_py = [None, None, None]
    for d in range(3):
        qy, qx = float(q_true[d, 0]), float(q_true[d, 1])
        px, py = qx, qy
        sep = sep_py[d]
        s = np.zeros((2*N, 2*N, 3), dtype=np.complex128)
        s[:, :, 0] = place_freq(sep[:, :, 0])
        s[:, :, 1] = _n_fourier_shift(place_freq(sep[:, :, 1]), kx=-px, ky=-py)
        s[:, :, 2] = _n_fourier_shift(place_freq(sep[:, :, 2]), kx=+px, ky=+py)
        shifted_py[d] = s
        metrics(s, mlb[f"shifted_d{d+1}"], f"shifted_d{d+1}")

    # -------- Step 5: otfToVector (band-OTF apply) --------
    print("\n--- Step 5: fine_d (otfToVector applied) ---")
    fine_py_total = np.zeros((2*N, 2*N), dtype=np.complex128)
    for d in range(3):
        qy, qx = float(q_true[d, 0]), float(q_true[d, 1])
        px, py = qx, qy
        s = shifted_py[d]
        f = np.zeros((2*N, 2*N, 3), dtype=np.complex128)
        f[:, :, 0] = otf_to_vector(s[:, :, 0].copy(), otf, band=1, kx=0.0, ky=0.0, use_att=1, write=0)
        f[:, :, 1] = otf_to_vector(s[:, :, 1].copy(), otf, band=2, kx=-px, ky=-py, use_att=1, write=0)
        f[:, :, 2] = otf_to_vector(s[:, :, 2].copy(), otf, band=2, kx=+px, ky=+py, use_att=1, write=0)
        metrics(f, mlb[f"fine_d{d+1}"], f"fine_d{d+1}")
        fine_py_total += f[:, :, 0] + f[:, :, 1] + f[:, :, 2]

    print("\n--- Step 6: fine (sum of 9 bands) ---")
    metrics(fine_py_total, mlb["fine"], "fine")

    # -------- Step 7: Wiener filters --------
    print("\n--- Step 7: Wiener filters ---")
    pxpy_list = [(float(q_true[d,1]), float(q_true[d,0])) for d in range(3)]
    K = int(max(np.ceil([np.hypot(px, py) for (px,py) in pxpy_list])))
    cutoff = np.floor(1.0*K)/float(otf.sample_lateral) + 1.0
    shape2n = (2*N, 2*N)
    otf_hifi_py = _write_apo_vector(shape2n, otf, cutoff=cutoff)
    mask_py = (otf_hifi_py != 0).astype(np.float64)
    wd_w1_py = _wiener_filter_W1(otf, shape2n, pxpy_list)
    wd_w2_py = _wiener_filter_W2(otf, shape2n, pxpy_list)
    apo_fwhm = 0.5*(cutoff - 1.0)
    apo_fwhm = min(0.5, round(apo_fwhm*100.0)/100.0)
    if apo_fwhm <= 0: apo_fwhm = 0.01
    apo_py = _apodize_gauss(shape2n, rad=apo_fwhm)
    Wk1_py = otf_hifi_py / (wd_w1_py + 1.2**2)
    Wk2_py = apo_py / (wd_w2_py + 0.1**2)

    metrics(otf_hifi_py, mlb["otfHiFi"], "otfHiFi")
    metrics(mask_py, mlb["mask"], "mask")
    metrics(wd_w1_py, mlb["wDenom_w1"], "wDenom_w1")
    metrics(wd_w2_py, mlb["wDenom_w2"], "wDenom_w2")
    metrics(apo_py, mlb["apo"], "apo")
    metrics(Wk1_py, mlb["Wk1"], "Wk1")
    metrics(Wk2_py, mlb["Wk2"], "Wk2")

    # -------- Step 8: assemble --------
    print("\n--- Step 8: assemble ---")
    fft_initial_py = fine_py_total * Wk1_py * mask_py
    fft_final_py = fft_initial_py * Wk2_py * mask_py
    metrics(fft_initial_py, mlb["fftInitialHiFi"], "fftInitialHiFi")
    metrics(fft_final_py, mlb["fftFinalHiFi"], "fftFinalHiFi")
    hifi_py = np.real(np.fft.ifft2(np.fft.fftshift(fft_final_py)))
    hifi_py = np.where(hifi_py < 0, 0, hifi_py)
    m_max = float(np.max(hifi_py))
    if m_max > 0: hifi_py = 255.0 * hifi_py / m_max
    metrics(hifi_py, mlb["hifi_final"], "hifi_final")


if __name__ == "__main__":
    main()
