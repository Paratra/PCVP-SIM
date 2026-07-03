"""Cramer-Rao Bound (CRB) for the SIM wave-vector estimation problem.

Setting
-------
We model a 2D-SIM frame under Gustafsson's forward model with Poisson shot
noise:

    mu_{d,m}(x) = [H * (o (1 + c_d cos(2 pi p_d . x + phi_{d,m})))](x) * I_ph + b

where ``H`` is the PSF, ``o`` is the sample, ``p_d`` is the wave-vector of the
d-th illumination direction (in cycles per metre), ``c_d`` is the modulation
contrast, ``phi_{d,m}`` are the phase offsets, ``I_ph`` is the photon scaling,
and ``b`` is the background.

For Poisson data the Fisher information for parameter vector theta is

    I(theta)_{kl} = sum_{x,d,m} (1/mu_{d,m}(x)) (d mu / d theta_k) (d mu / d theta_l).

For the 2-parameter wave-vector p_d = (p_dy, p_dx) (treating sample, OTF,
contrast, phase offsets as known/nuisance), taking derivatives of mu with
respect to each component of p_d gives a closed-form expression in terms of the
OTF-blurred product of the sample and the derivative of the illumination
pattern. This module implements that computation and returns both the full 2x2
Fisher matrix per direction and the resulting CRB on wave-vector components.

References
----------
* Kay, "Fundamentals of Statistical Signal Processing: Estimation Theory", 1993.
* Chao et al., "Fisher information theory for parameter estimation in single
  molecule microscopy," J. Opt. Soc. Am. A 33 (2016).
* Heintzmann & Huser, "Super-Resolution Structured Illumination Microscopy,"
  Chem. Rev. 117 (2017): 13890 — background on SIM theory.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from vpsim.fft_utils import (
    build_pupil,
    otf_from_pupil,
    make_space_grid,
    fft2c,
    ifft2c,
)


def _forward_frame(obj: np.ndarray, otf: np.ndarray,
                    X: np.ndarray, Y: np.ndarray,
                    k: float, theta: float, phi: float, contrast: float,
                    Iph: float, background: float) -> np.ndarray:
    """Noise-free forward model for a single SIM frame mu_{d,m}(x)."""
    kx = k * np.cos(theta); ky = k * np.sin(theta)
    illum = 1.0 + contrast * np.cos(2 * np.pi * (kx * X + ky * Y) + phi)
    field = obj * illum
    img = np.real(ifft2c(fft2c(field) * otf))
    img = Iph * img + background
    return np.clip(img, 0.0, None)


def _d_forward_dp(obj: np.ndarray, otf: np.ndarray,
                   X: np.ndarray, Y: np.ndarray,
                   k: float, theta: float, phi: float, contrast: float,
                   Iph: float) -> Tuple[np.ndarray, np.ndarray]:
    """Partial derivatives d mu / d p_x and d mu / d p_y for a single frame.

    With p = (p_x, p_y) = (k cos theta, k sin theta) and illumination
    g(x; p) = 1 + c cos(2 pi (p_x x + p_y y) + phi), we have

        d g / d p_x = -2 pi x c sin(2 pi (p_x x + p_y y) + phi),
        d g / d p_y = -2 pi y c sin(2 pi (p_x x + p_y y) + phi).

    The derivative of the observed mean mu = I_ph * (H * (o g)) is

        d mu / d p_j = I_ph * (H * (o d g / d p_j)).

    Units: X, Y are in metres; p is in cycles/metre. The factor 2 pi converts
    cycles to radians.
    """
    kx = k * np.cos(theta); ky = k * np.sin(theta)
    phase = 2 * np.pi * (kx * X + ky * Y) + phi
    s = np.sin(phase)
    dg_dpx = -2 * np.pi * X * contrast * s  # shape (H, W)
    dg_dpy = -2 * np.pi * Y * contrast * s
    dmu_dpx = Iph * np.real(ifft2c(fft2c(obj * dg_dpx) * otf))
    dmu_dpy = Iph * np.real(ifft2c(fft2c(obj * dg_dpy) * otf))
    return dmu_dpx, dmu_dpy


def fisher_information_q(obj: np.ndarray, meta: Dict[str, Any],
                          direction: int,
                          readout_var: float = 0.0) -> np.ndarray:
    """Fisher information matrix I(p_d) for the wave-vector of direction ``d``.

    Parameters
    ----------
    obj : (H, W) array
        The true sample (known, used as plug-in for theoretical CRB).
    meta : dict
        Metadata dict as returned by ``simulate_stack``.
    direction : int
        Direction index d in {0, ..., n_angles-1}.
    readout_var : float, default 0.0
        Additional Gaussian read-noise variance in photons^2 per pixel. If
        positive, uses the Poisson+Gaussian log-likelihood approximation
        ``I_{kl} = sum (1 / (mu + sigma^2)) (d mu / d theta_k) (d mu / d theta_l)``
        (exact for Gaussian-only, a standard Poisson+Gaussian approximation).

    Returns
    -------
    I : (2, 2) array
        Fisher information for (p_x, p_y) of direction ``d``, in units of
        (cycles/metre)^{-2}.
    """
    H = int(meta["H"]); W = int(meta["W"])
    dx = float(meta["dx"])
    X, Y = make_space_grid(H, W, dx)

    z = {int(k): float(v) for k, v in (meta.get("zernike_coeffs", {}) or {}).items()}
    P, _, _, _ = build_pupil(H, W, dx,
                              float(meta["NA_det"]),
                              float(meta["lambda_em"]), z)
    otf, _ = otf_from_pupil(P)

    thetas = np.asarray(meta["thetas_rad"], dtype=np.float64)
    phases = np.asarray(meta["phases_rad"], dtype=np.float64)
    k = float(meta["k_illum_cpm"])
    contrast = float(meta["contrast"])
    Iph = float(meta.get("Iph", 1.0))  # will be overridden via forward mu
    # meta does not store Iph directly; use sum(frame_mean) to recover scaling.
    # We reconstruct from SimParams via separate argument; instead, we let caller
    # pass Iph through meta['Iph_override'].
    # For correctness we read it from the caller-supplied meta explicitly:
    if "Iph_override" in meta:
        Iph = float(meta["Iph_override"])
    background = float(meta.get("background", 0.0))

    n_phases = int(phases.shape[1])
    theta_d = float(thetas[direction])
    phases_d = phases[direction]

    I = np.zeros((2, 2), dtype=np.float64)
    for m in range(n_phases):
        phi = float(phases_d[m])
        mu = _forward_frame(obj, otf, X, Y, k, theta_d, phi,
                            contrast, Iph, background)
        dmu_dpx, dmu_dpy = _d_forward_dp(obj, otf, X, Y, k, theta_d, phi,
                                          contrast, Iph)
        denom = mu + readout_var
        denom = np.maximum(denom, 1e-12)
        inv = 1.0 / denom
        I[0, 0] += float(np.sum(inv * dmu_dpx * dmu_dpx))
        I[1, 1] += float(np.sum(inv * dmu_dpy * dmu_dpy))
        I[0, 1] += float(np.sum(inv * dmu_dpx * dmu_dpy))
    I[1, 0] = I[0, 1]
    return I


def crb_q_single_direction(obj: np.ndarray, meta: Dict[str, Any],
                            direction: int,
                            readout_var: float = 0.0) -> Dict[str, Any]:
    """CRB for a single direction's wave-vector.

    Returns a dict with keys:
    - ``I``: 2x2 Fisher matrix (units: m^2, for p in cyc/m).
    - ``crb_px_cpm``, ``crb_py_cpm``: CRB sqrt-variance on p_x, p_y (cyc/m).
    - ``crb_q_pix``: 2-vector of CRB in pixel-domain cycles (q = p * H * dx).
    - ``crb_norm_pix``: sqrt(trace) of CRB in pixel units.
    """
    I = fisher_information_q(obj, meta, direction, readout_var=readout_var)
    try:
        C = np.linalg.inv(I)
    except np.linalg.LinAlgError:
        C = np.linalg.pinv(I)
    H = int(meta["H"]); W = int(meta["W"]); dx = float(meta["dx"])
    crb_py_cpm = float(np.sqrt(max(C[1, 1], 0.0)))
    crb_px_cpm = float(np.sqrt(max(C[0, 0], 0.0)))
    # Convert to pixel-domain q = p * H * dx:
    crb_qy_pix = crb_py_cpm * H * dx
    crb_qx_pix = crb_px_cpm * W * dx
    return {
        "I": I,
        "C": C,
        "crb_px_cpm": crb_px_cpm,
        "crb_py_cpm": crb_py_cpm,
        "crb_qy_pix": float(crb_qy_pix),
        "crb_qx_pix": float(crb_qx_pix),
        "crb_norm_pix": float(np.sqrt(crb_qy_pix**2 + crb_qx_pix**2)),
    }


def crb_q(obj: np.ndarray, meta: Dict[str, Any],
          readout_var: float = 0.0) -> Dict[str, np.ndarray]:
    """CRB across all directions. Returns arrays of shape (n_dirs, ...)."""
    n = int(meta.get("n_angles", len(meta["thetas_rad"])))
    out_px = np.zeros(n); out_py = np.zeros(n)
    out_qy = np.zeros(n); out_qx = np.zeros(n); out_norm = np.zeros(n)
    Is = np.zeros((n, 2, 2)); Cs = np.zeros((n, 2, 2))
    for d in range(n):
        r = crb_q_single_direction(obj, meta, d, readout_var=readout_var)
        out_px[d] = r["crb_px_cpm"]; out_py[d] = r["crb_py_cpm"]
        out_qy[d] = r["crb_qy_pix"]; out_qx[d] = r["crb_qx_pix"]
        out_norm[d] = r["crb_norm_pix"]
        Is[d] = r["I"]; Cs[d] = r["C"]
    return {
        "crb_px_cpm": out_px,
        "crb_py_cpm": out_py,
        "crb_qy_pix": out_qy,
        "crb_qx_pix": out_qx,
        "crb_norm_pix": out_norm,
        "I_per_dir": Is,
        "C_per_dir": Cs,
    }


def compute_crb_for_sim(obj: np.ndarray, meta: Dict[str, Any],
                         Iph: float, background: float,
                         readout_var: float = 0.0) -> Dict[str, np.ndarray]:
    """Convenience: inject Iph/background into meta, then compute CRB."""
    m = dict(meta)
    m["Iph_override"] = float(Iph)
    m["background"] = float(background)
    return crb_q(obj, m, readout_var=readout_var)
