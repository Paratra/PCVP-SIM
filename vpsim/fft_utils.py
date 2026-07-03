from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

# ---- FFT helpers (unitary-ish, centered) ----
def fft2c(x: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x)))

def ifft2c(X: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(X)))

def make_freq_axes(H: int, W: int, dx: float):
    fx = np.fft.fftshift(np.fft.fftfreq(W, d=dx))  # cycles/m
    fy = np.fft.fftshift(np.fft.fftfreq(H, d=dx))
    return fx, fy

def make_freq_grid(H: int, W: int, dx: float):
    fx, fy = make_freq_axes(H, W, dx)
    FX, FY = np.meshgrid(fx, fy)
    FR = np.sqrt(FX**2 + FY**2)
    TH = np.arctan2(FY, FX)
    return FX, FY, FR, TH

def make_space_axes(H: int, W: int, dx: float):
    x = (np.arange(W) - W // 2) * dx
    y = (np.arange(H) - H // 2) * dx
    return x, y

def make_space_grid(H: int, W: int, dx: float):
    x, y = make_space_axes(H, W, dx)
    X, Y = np.meshgrid(x, y)
    return X, Y

# ---- Zernike polynomials (Noll indexing) ----
@lru_cache(maxsize=256)
def noll_to_nm(j: int) -> Tuple[int, int]:
    """
    Correct Noll indexing (widely used in optics):
      1:(0,0); 2:(1,-1); 3:(1,1); 4:(2,0); 5:(2,-2); 6:(2,2);
      7:(3,-1); 8:(3,1); 9:(3,-3); 10:(3,3);
      11:(4,0); 12:(4,-2); 13:(4,2); 14:(4,-4); 15:(4,4); ...
    Returns (n, m) for j>=1.
    """
    if j < 1:
        raise ValueError("Noll index j must be >= 1.")
    # Find radial degree n such that j <= (n+1)(n+2)/2
    n = 0
    while j > (n + 1) * (n + 2) // 2:
        n += 1
    j_start = n * (n + 1) // 2 + 1  # first j at this n
    k = j - j_start                  # 0-based index within row
    if n % 2 == 0:
        # even n: m sequence 0, -2, +2, -4, +4, ...
        if k == 0:
            m = 0
        else:
            m = (-1) ** k * (2 * ((k + 1) // 2))
    else:
        # odd n:  m sequence -1, +1, -3, +3, ...
        m = (-1) ** (k + 1) * (2 * ((k + 2) // 2) - 1)
    return int(n), int(m)

@lru_cache(maxsize=512)
def _radial_coeffs(n: int, m: int) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    """Precompute (power, coeff) pairs for R_n^m(r)."""
    m = abs(int(m))
    n = int(n)
    if (n - m) % 2 != 0:
        return tuple(), tuple()
    kmax = (n - m) // 2
    powers = []
    coeffs = []
    for k in range(kmax + 1):
        # scalar coefficient (no r-dependence)
        c = (
            ((-1) ** k)
            * math.factorial(n - k)
            / (
                math.factorial(k)
                * math.factorial((n + m) // 2 - k)
                * math.factorial((n - m) // 2 - k)
            )
        )
        powers.append(n - 2 * k)
        coeffs.append(float(c))
    return tuple(powers), tuple(coeffs)

def zernike_radial(n: int, m: int, r: np.ndarray) -> np.ndarray:
    m = abs(int(m))
    if (n - m) % 2 != 0:
        return np.zeros_like(r, dtype=np.float64)
    powers, coeffs = _radial_coeffs(int(n), int(m))
    R = np.zeros_like(r, dtype=np.float64)
    for p, c in zip(powers, coeffs):
        R += c * (r ** p)
    return R

def zernike(j: int, r: np.ndarray, th: np.ndarray) -> np.ndarray:
    n, m = noll_to_nm(int(j))
    R = zernike_radial(n, m, r)
    if m == 0:
        Z = R
    elif m > 0:
        Z = R * np.cos(m * th)
    else:
        Z = R * np.sin(-m * th)
    # Noll normalization: unit RMS over the unit disk.
    Z = Z * (np.sqrt(n + 1.0) if m == 0 else np.sqrt(2.0 * (n + 1.0)))
    return Z

# ---- Pupil / OTF construction ----
def coherent_cutoff(NA_det: float, lambda_em: float) -> float:
    # cycles/m
    return float(NA_det) / float(lambda_em)

def incoherent_cutoff(NA_det: float, lambda_em: float) -> float:
    # cycles/m
    return 2.0 * float(NA_det) / float(lambda_em)

# Internal caches to make iterative AO fitting fast.
# Keyed only by the grid/optics (NOT by the coefficient values).
_PUPIL_GRID_CACHE: Dict[Tuple[int, int, float, float, float], Dict[str, object]] = {}

def _get_pupil_grid_cached(
    H: int,
    W: int,
    dx: float,
    NA_det: float,
    lambda_em: float,
) -> Dict[str, object]:
    key = (int(H), int(W), float(dx), float(NA_det), float(lambda_em))
    if key in _PUPIL_GRID_CACHE:
        return _PUPIL_GRID_CACHE[key]
    FX, FY, FR, TH = make_freq_grid(H, W, dx)
    fc = coherent_cutoff(NA_det, lambda_em)
    rho = FR / (fc + 1e-30)
    pupil_mask = (rho <= 1.0)
    entry: Dict[str, object] = {
        "FX": FX,
        "FY": FY,
        "FR": FR,
        "TH": TH,
        "fc": float(fc),
        "rho": rho,
        "mask": pupil_mask,
        "Z": {},  # maps: j -> Z_j(rho,theta)
    }
    _PUPIL_GRID_CACHE[key] = entry
    return entry

def build_pupil(
    H: int,
    W: int,
    dx: float,
    NA_det: float,
    lambda_em: float,
    zernike_coeffs: Dict[int, float] | None = None,
):
    """
    Returns:
      P           : complex pupil, values inside unit circle (coherent cutoff), zero outside
      fc          : coherent cutoff frequency (cycles/m)
      phase_map   : unwrapped phase (radians), computed over the full plane;
                    RMS is only calculated inside the mask
      pupil_mask  : boolean mask (rho<=1)

    Notes on units / normalization:
      - zernike_coeffs values are in **waves RMS** at lambda_em (Noll-normalized Zernikes).
      - phase_map is in **radians**: phase = 2π * sum_j (a_j[waves] * Z_j).
    """
    zernike_coeffs = zernike_coeffs or {}
    grid = _get_pupil_grid_cached(H, W, dx, NA_det, lambda_em)
    rho = grid["rho"]  # type: ignore[assignment]
    TH = grid["TH"]    # type: ignore[assignment]
    pupil_mask = grid["mask"]  # type: ignore[assignment]
    fc = grid["fc"]    # type: ignore[assignment]
    Zcache: Dict[int, np.ndarray] = grid["Z"]  # type: ignore[assignment]

    # Unwrapped phase (coefficients in units of waves -> radians)
    if len(zernike_coeffs) > 0:
        phase = np.zeros((H, W), dtype=np.float64)
        for j, a_waves in zernike_coeffs.items():
            j = int(j)
            if j not in Zcache:
                Zj = zernike(j, rho, TH).astype(np.float64, copy=False)
                # Outside the pupil we do not care; keep zeros to avoid huge phases in debug views.
                Zj = np.where(pupil_mask, Zj, 0.0)
                Zcache[j] = Zj
            phase += (2.0 * np.pi) * float(a_waves) * Zcache[j]
    else:
        phase = np.zeros((H, W), dtype=np.float64)

    P = pupil_mask.astype(np.complex128) * np.exp(1j * phase)
    return P, float(fc), phase, pupil_mask

def otf_from_pupil(P: np.ndarray):
    """Compute incoherent OTF from complex pupil: PSF = |ifft2c(P)|^2; OTF = fft2c(PSF). Normalize OTF(0)=1."""
    PSF_amp = ifft2c(P)
    PSF = np.abs(PSF_amp) ** 2
    PSF /= PSF.sum() + 1e-12
    OTF = fft2c(PSF)
    OTF /= (np.real(OTF[OTF.shape[0] // 2, OTF.shape[1] // 2]) + 1e-12)
    return OTF, PSF

def nyquist_check(dx: float, fc_incoh: float):
    fN = 1.0 / (2.0 * float(dx))
    return float(fc_incoh) <= 0.9 * fN, fN
