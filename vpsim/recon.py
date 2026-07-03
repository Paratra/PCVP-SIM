"""Core reconstruction primitives for SIM.

This module holds the small set of building blocks used by every benchmarking
code path (demodulation, Fourier shifts, masks, save_json). The heavier CORA-SIM
machinery has been split out:

* :mod:`vpsim.recon_phase` — phase-difference / overlap / weights tooling.
* :mod:`vpsim.cora_lm`     — LM aberration fit, grid init, multistart, fuse.
* :mod:`vpsim.recon_ui`    — interactive matplotlib ROI peak picker.

For backward compatibility, importing the legacy names (``lm_fit_aberrations_fftutils``,
``compute_observed_phase_diff``, ``ui_estimate_q_from_bands``, ...) directly from
``vpsim.recon`` still works via :pep:`562` lazy loading — see ``__getattr__`` below.
Function bodies were not modified during the split.
"""

from __future__ import annotations
from typing import Dict, Tuple, Sequence, Optional, Any
import json
import os
import numpy as np

# Reuse local fft_utils for consistency inside this unified package.
from .fft_utils import fft2c, ifft2c

Pair = Tuple[Tuple[int, int], Tuple[int, int]]  # ((theta_a, sigma_a), (theta_b, sigma_b))

# ---------------------------
# Stack shaping & demodulation
# ---------------------------
def _coerce_to_3x3_stack(imgs: np.ndarray) -> np.ndarray:
    arr = np.asarray(imgs)
    if arr.ndim == 4 and arr.shape[0]==3 and arr.shape[1]==3:
        return arr
    if arr.ndim == 3 and arr.shape[0] == 9:
        return arr.reshape(3,3,*arr.shape[-2:])
    if arr.ndim == 3 and arr.shape[-1] == 9:
        return arr.transpose(2,0,1).reshape(3,3,*arr.shape[:2])
    if arr.ndim == 4 and arr.shape[-2]==3 and arr.shape[-1]==3:
        return arr.transpose(2,3,0,1)
    raise ValueError(f"imgs must be (3,3,H,W) or (9,H,W) or (H,W,9) or (H,W,3,3); got {arr.shape}")

def demodulate_three_phase_single_dir(
    imgs_theta: np.ndarray,
    phases: Optional[Sequence[float]] = None,
    assume_in_spatial: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Frequency-domain demodulation (3-phase). Returns B0, B+, B- in centered Fourier domain.
    """
    if imgs_theta.shape[0] != 3:
        raise ValueError("imgs_theta must have shape (3,H,W)")
    if phases is None:
        phases = np.array([0.0, 2*np.pi/3.0, 4*np.pi/3.0], dtype=np.float64)
    else:
        phases = np.asarray(phases, dtype=np.float64).ravel()
        if phases.size != 3:
            raise ValueError("phases must have length 3")

    # move to frequency domain if needed
    if assume_in_spatial:
        F = np.stack([fft2c(imgs_theta[m]) for m in range(3)], axis=0)  # (3,H,W)
    else:
        F = imgs_theta.astype(np.complex128, copy=False)

    # design matrix & pseudo-inverse
    A = np.stack([
        np.ones(3, dtype=np.complex128),
        np.exp(1j*phases),
        np.exp(-1j*phases)
    ], axis=1)  # (3,3)
    A_pinv = np.linalg.pinv(A)

    H, W = F.shape[-2], F.shape[-1]
    I = F.reshape(3, -1)
    X = A_pinv @ I
    B0, Bp, Bm = X[0].reshape(H,W), X[1].reshape(H,W), X[2].reshape(H,W)
    return B0, Bp, Bm

def demodulate_3dirs_3phases(
    imgs: np.ndarray,
    phases_per_dir: Optional[np.ndarray] = None,
    assume_in_spatial: bool = True,
) -> Tuple[Dict[Tuple[int,int], np.ndarray], np.ndarray]:
    arr = _coerce_to_3x3_stack(imgs)
    if phases_per_dir is None:
        phases_per_dir = np.tile(np.array([0.0, 2*np.pi/3.0, 4*np.pi/3.0], dtype=np.float64), (3,1))
    else:
        phases_per_dir = np.asarray(phases_per_dir, dtype=np.float64)
        if phases_per_dir.shape != (3,3):
            raise ValueError("phases_per_dir must have shape (3,3)")
    bands: Dict[Tuple[int,int], np.ndarray] = {}
    B_stack = np.zeros((3,3,arr.shape[-2], arr.shape[-1]), dtype=np.complex128)
    for theta in range(3):
        B0,Bp,Bm = demodulate_three_phase_single_dir(arr[theta], phases=phases_per_dir[theta], assume_in_spatial=assume_in_spatial)
        bands[(theta,0)] = B0
        bands[(theta,+1)] = Bp
        bands[(theta,-1)] = Bm
        B_stack[theta,0],B_stack[theta,1],B_stack[theta,2] = B0,Bp,Bm
    return bands, B_stack

def check_demod_reconstruction(
    imgs: np.ndarray, bands: Dict[Tuple[int,int], np.ndarray],
    phases_per_dir: Optional[np.ndarray] = None, assume_in_spatial: bool = True
) -> np.ndarray:
    arr = _coerce_to_3x3_stack(imgs)
    if phases_per_dir is None:
        phases_per_dir = np.tile(np.array([0.0, 2*np.pi/3.0, 4*np.pi/3.0], dtype=np.float64), (3,1))
    errs = []
    for theta in range(3):
        F = np.stack([fft2c(arr[theta,m]) for m in range(3)], axis=0) if assume_in_spatial else arr[theta]
        B0 = bands[(theta,0)]; Bp = bands[(theta,+1)]; Bm = bands[(theta,-1)]
        phi = phases_per_dir[theta]
        F_hat = (B0[None,:,:]
                 + Bp[None,:,:]*np.exp(1j*phi)[:,None,None]
                 + Bm[None,:,:]*np.exp(-1j*phi)[:,None,None])
        err = np.linalg.norm(F - F_hat) / (np.linalg.norm(F) + 1e-12)
        errs.append(err)
    return np.array(errs, dtype=np.float64)


# ---------------------------
# Fourier shift & alignment
# ---------------------------
def fourier_shift_spectrum(F: np.ndarray, delta: Sequence[float]) -> np.ndarray:
    F = np.asarray(F)
    if F.ndim != 2: raise ValueError("F must be 2D.")
    dy, dx = float(delta[0]), float(delta[1])
    H, W = F.shape
    f = ifft2c(F)
    y = np.arange(H, dtype=np.float64); x = np.arange(W, dtype=np.float64)
    yy, xx = np.meshgrid(y, x, indexing='ij')
    phase = np.exp(-1j * 2.0 * np.pi * (dy * yy / H + dx * xx / W))
    g = f * phase
    return fft2c(g).astype(F.dtype, copy=False)

def align_bands(bands: Dict[Tuple[int,int], np.ndarray], q_pix_per_dir: np.ndarray) -> Dict[Tuple[int,int], np.ndarray]:
    q_pix_per_dir = np.asarray(q_pix_per_dir, dtype=np.float64)
    if q_pix_per_dir.shape != (3,2):
        raise ValueError("q_pix_per_dir must be shape (3,2)")
    Y = {}
    for theta in range(3):
        q_dy, q_dx = q_pix_per_dir[theta]
        Y[(theta,0)]  = bands[(theta,0)]
        Y[(theta,+1)] = fourier_shift_spectrum(bands[(theta,+1)], ( q_dy,  q_dx))
        Y[(theta,-1)] = fourier_shift_spectrum(bands[(theta,-1)], (-q_dy, -q_dx))
    return Y

def _argmax2d_indices(A: np.ndarray) -> Tuple[int,int]:
    idx = int(np.argmax(np.abs(A))); return np.unravel_index(idx, A.shape)

def check_alignment_max_offset(Y: Dict[Tuple[int,int], np.ndarray]) -> np.ndarray:
    offsets = np.zeros((3,2,2), dtype=np.float64)
    for theta in range(3):
        for j, sigma in enumerate((+1,-1)):
            F = Y[(theta, sigma)]; H,W = F.shape; cy,cx = H//2, W//2
            y0,x0 = _argmax2d_indices(F); offsets[theta,j,0] = float(y0 - cy); offsets[theta,j,1] = float(x0 - cx)
    return offsets

# ---------------------------
# Step 3: support, masks, ratios, weights (primitives only — see recon_phase for the rest)
# ---------------------------
def wrap_to_pi(phi: np.ndarray) -> np.ndarray:
    return (phi + np.pi) % (2.0*np.pi) - np.pi

def radial_map(shape: Tuple[int,int]) -> np.ndarray:
    H,W = shape; cy,cx = H//2, W//2
    y = np.arange(H, dtype=np.float64); x = np.arange(W, dtype=np.float64)
    yy, xx = np.meshgrid(y, x, indexing='ij'); return np.sqrt((yy-cy)**2 + (xx-cx)**2)

def build_support_mask(
    Y: Dict[Tuple[int,int], np.ndarray],
    circle_frac: float = 0.98,
    inner_frac: float = 0.0,
    otfs: Optional[Dict[Tuple[int,int], np.ndarray]] = None,
    otf_amp_thresh: float = 0.02,
    min_support_frac: float = 0.0,
    relax_iters: int = 3,
) -> np.ndarray:
    any_key = next(iter(Y)); H,W = Y[any_key].shape
    rad = radial_map((H,W)); r_max = 0.5 * min(H,W) * float(circle_frac)
    r_max = max(r_max, 1.0)
    base = (rad <= r_max)
    if inner_frac > 0.0:
        r_min = float(inner_frac) * r_max
        base &= (rad >= r_min)
    if otfs is not None:
        masks = []
        for He in otfs.values():
            A = np.abs(He)
            thr = float(otf_amp_thresh) * (np.max(A) + 1e-16)
            masks.append(A > thr)
        if masks:
            otf_union = masks[0].copy()
            for m in masks[1:]:
                otf_union |= m
            mask = base & otf_union
            if min_support_frac > 0.0:
                base_count = int(np.count_nonzero(base))
                if base_count > 0:
                    frac = float(np.count_nonzero(mask)) / float(base_count)
                    if frac < float(min_support_frac):
                        thr_scale = 1.0
                        for _ in range(int(relax_iters)):
                            thr_scale *= 0.5
                            masks = []
                            for He in otfs.values():
                                A = np.abs(He)
                                thr = float(otf_amp_thresh) * thr_scale * (np.max(A) + 1e-16)
                                masks.append(A > thr)
                            otf_union = masks[0].copy()
                            for m in masks[1:]:
                                otf_union |= m
                            mask = base & otf_union
                            frac = float(np.count_nonzero(mask)) / float(base_count)
                            if frac >= float(min_support_frac):
                                break
                        if frac < float(min_support_frac):
                            return base
            return mask
    return base


# ---------------------------
# Utilities: save JSON
# ---------------------------
def save_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ---------------------------
# Backward-compat re-exports (PEP 562 lazy attribute loader)
#
# Anything previously imported from ``vpsim.recon`` that has been moved to
# ``recon_phase``/``cora_lm``/``recon_ui`` is still available here on first
# attribute access. This avoids circular-import problems that a top-level
# ``from .recon_phase import *`` would create.
# ---------------------------

_BACKCOMPAT_TO_MODULE: Dict[str, str] = {
    # recon_phase
    "build_pair_list": "recon_phase",
    "_robust_thresh_from_amp": "recon_phase",
    "compute_overlap_masks": "recon_phase",
    "compute_complex_ratios": "recon_phase",
    "_unwrap_phase_masked": "recon_phase",
    "_unwrap_phase_component": "recon_phase",
    "_unwrap_with_amp_mask": "recon_phase",
    "compute_observed_phase_diff": "recon_phase",
    "compute_weights": "recon_phase",
    "summarize_phase_stats": "recon_phase",
    "make_bands_for_phase_diff": "recon_phase",
    "build_pair_list_phase": "recon_phase",
    # cora_lm
    "build_lm_dataset": "cora_lm",
    "_gather_sw_Eobs": "cora_lm",
    "_gather_amp_obs": "cora_lm",
    "_gather_amp_for_dataset": "cora_lm",
    "_gather_E_for_dataset": "cora_lm",
    "_unit": "cora_lm",
    "compute_H_e_maps_fftutils": "cora_lm",
    "compute_E_mod_maps_from_H": "cora_lm",
    "lm_fit_aberrations_fftutils": "cora_lm",
    "dataset_loss_fftutils": "cora_lm",
    "axisymmetric_grid_init_fftutils": "cora_lm",
    "single_mode_grid_init_fftutils": "cora_lm",
    "multistart_fit_aberrations_fftutils": "cora_lm",
    "fuse_reconstruction": "cora_lm",
    # recon_ui
    "_amp_image": "recon_ui",
    "_draw_center_cross": "recon_ui",
    "_ROISelector": "recon_ui",
    "_two_pass_peak": "recon_ui",
    "_RefinePreview": "recon_ui",
    "_pick_peak_ui_two_pass": "recon_ui",
    "ui_estimate_q_from_bands": "recon_ui",
}


def __getattr__(name: str):
    """Lazy attribute loader for backward compatibility (:pep:`562`).

    Returns a symbol that has been moved from ``recon`` into one of
    ``recon_phase`` / ``cora_lm`` / ``recon_ui``. Raises ``AttributeError`` for
    truly unknown names so other introspection paths behave normally.
    """
    submod = _BACKCOMPAT_TO_MODULE.get(name)
    if submod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    mod = import_module(f".{submod}", package=__package__)
    value = getattr(mod, name)
    globals()[name] = value  # cache so subsequent accesses skip __getattr__
    return value
