"""Complex-ratio Wiener fusion SIM reconstruction (CORA-Recon).

Self-contained 2D-SIM reconstructor port of the fusion stage in
``corasim_complex_ratio_fixed/src/recon_utils.py::fuse_reconstruction``
(Song et al., SIM-AO complex-ratio aberration estimation series).

Pipeline
--------
1. **Demodulate** the (9, H, W) stack into 9 frequency-domain bands
   ``B[(theta, sigma)] for theta=0..2, sigma in {0, +1, -1}`` using
   :func:`vpsim.recon.demodulate_3dirs_3phases` (centered FFT convention,
   shared with the simulator forward model).
2. **Embed** every native-grid band (H, W) into a centered 2H x 2W canvas
   in the frequency domain.
3. **Shift** each ±1 band on the 2x grid to its proper SR position:
       Y[(theta, 0)]  = B0
       Y[(theta, +1)] = fourier_shift(B+, (+qy, +qx))
       Y[(theta, -1)] = fourier_shift(B-, (-qy, -qx))
   This places each band's "DC-of-object" content at its true sample-plane
   spatial frequency, identically to the SIM forward model.
4. **Build a calibrated OTF** on the 2x grid via
   :func:`vpsim.fft_utils.build_pupil` + :func:`otf_from_pupil`. Optionally
   accept Zernike coefficients to model residual aberrations.
5. **Compute per-band OTFs** ``H_e`` by Fourier-shifting the calibrated OTF
   to each band's centre.
6. **Mask by the union support** of ``sum_e |H_e|^2`` (a hard threshold at
   ``support_thresh_rel * max``) so that pixels outside the SIM "petal"
   coverage stay zero and don't get amplified by Wiener.
7. **Complex Wiener fusion** with per-pixel band weights
   ``W_e = |H_e|^2 / sum_e |H_e|^2``::

        S = sum_e W_e * conj(H_e) * Y_e / (|H_e|^2 + mu)

   where ``mu = mu_rel * max(sum_e |H_e|^2)`` is a single global
   regularisation constant. This is a per-band matched filter inside a
   Wiener denominator.
8. **Inverse FFT** -> real-valued super-resolution image of shape
   ``(2H, 2W)``.

How CORA differs from HiFi-SIM
------------------------------
HiFi-SIM (Wen et al., 2021) uses two stacked Wiener filters with a
hand-tuned apodisation scheme tuned for real fluorescence data. On clean
synthetic stacks with very thin sub-resolution structures it tends to
over-sharpen and leave OTF-sidelobe ringing along filaments.

CORA-Recon uses a single Wiener stage with a calibrated OTF and a
data-driven union support mask. There is no apodisation Gaussian and no
DC-notch attenuation. On clean synthetic data this produces a smoother
super-resolution reconstruction without the HiFi-style ringing, at the
cost of less aggressive contrast enhancement in noisy regimes.

Convention
----------
* ``stack`` shape: ``(n_angles * n_phases, H, W)`` in angle-major order
  (matches :func:`vpsim.simulate_stack`).
* ``q_dy_dx`` shape: ``(3, 2)`` in N-grid pixel units, laid out as
  ``(qy, qx)``. q stays in the *same* pixel units when going to the 2x
  grid (since ``Δf' = 1/(H'·dx') = 1/(H·dx)``).
* Output: ``(2H, 2W)`` real-valued image, normalised so ``max == 255``.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .fft_utils import build_pupil, fft2c, ifft2c, otf_from_pupil
from .recon import demodulate_3dirs_3phases


__all__ = ["cora_reconstruct"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _embed_center(F: np.ndarray, H_out: int, W_out: int) -> np.ndarray:
    """Embed a centered-FFT spectrum into a larger centered canvas."""
    H_in, W_in = F.shape
    if H_out < H_in or W_out < W_in:
        raise ValueError(f"target ({H_out},{W_out}) smaller than source ({H_in},{W_in})")
    out = np.zeros((H_out, W_out), dtype=F.dtype)
    y0 = (H_out - H_in) // 2
    x0 = (W_out - W_in) // 2
    out[y0:y0 + H_in, x0:x0 + W_in] = F
    return out


def _fourier_shift_spectrum(F: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Shift a centered-FFT spectrum by ``(dy, dx)`` pixels via spatial-domain
    phase ramp. Pixel units refer to the array on which ``F`` lives. Output
    is always complex (the shift introduces a non-trivial phase even when
    the input spectrum is purely real-valued).
    """
    H, W = F.shape
    f = ifft2c(F.astype(np.complex128, copy=False))
    yy = np.arange(H, dtype=np.float64)[:, None]
    xx = np.arange(W, dtype=np.float64)[None, :]
    phase = np.exp(-1j * 2.0 * np.pi * (dy * yy / float(H) + dx * xx / float(W)))
    return fft2c(f * phase)


def _make_band_dict_2x(
    bands_native: Dict[Tuple[int, int], np.ndarray],
    q_dy_dx: np.ndarray,
    H2: int,
    W2: int,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Embed bands into 2x canvas and shift ±1 bands to their SR positions.

    Returns the dict ``Y`` consumed by the fusion step.
    """
    bands_2x = {k: _embed_center(F, H2, W2) for k, F in bands_native.items()}
    Y: Dict[Tuple[int, int], np.ndarray] = {}
    for theta in range(3):
        qy, qx = float(q_dy_dx[theta, 0]), float(q_dy_dx[theta, 1])
        Y[(theta, 0)]  = bands_2x[(theta, 0)]
        Y[(theta, +1)] = _fourier_shift_spectrum(bands_2x[(theta, +1)], +qy, +qx)
        Y[(theta, -1)] = _fourier_shift_spectrum(bands_2x[(theta, -1)], -qy, -qx)
    return Y


def _compute_H_e_maps(
    H_otf_2x: np.ndarray,
    q_dy_dx: np.ndarray,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Replicate the simulator's frequency-shift convention for SIM bands.
    The (+1) channel sees ``H(u + q)`` and (-1) sees ``H(u - q)`` (matching
    the demodulation that produced ``Y``).
    """
    Hmaps: Dict[Tuple[int, int], np.ndarray] = {}
    for theta in range(3):
        qy, qx = float(q_dy_dx[theta, 0]), float(q_dy_dx[theta, 1])
        Hmaps[(theta, 0)]  = H_otf_2x
        Hmaps[(theta, +1)] = _fourier_shift_spectrum(H_otf_2x, +qy, +qx)
        Hmaps[(theta, -1)] = _fourier_shift_spectrum(H_otf_2x, -qy, -qx)
    return Hmaps


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def cora_reconstruct(
    stack: np.ndarray,
    meta: dict,
    q_dy_dx: np.ndarray,
    pha_off_per_dir: Optional[np.ndarray] = None,
    mu_rel: float = 1e-3,
    zernike_coeffs: Optional[Dict[int, float]] = None,
    support_thresh_rel: float = 1e-4,
    modulation_per_dir: Optional[np.ndarray] = None,
    return_intermediates: bool = False,
) -> np.ndarray:
    """Complex-ratio Wiener-fusion SIM reconstruction at 2x super-resolution.

    Parameters
    ----------
    stack : (9, H, W) float array
        Raw SIM frames, angle-major order (same as ``vpsim.simulate_stack``).
    meta : dict
        Must contain ``H``, ``W``, ``dx`` (m/pixel), ``NA_det``,
        ``lambda_em`` (m). ``n_angles`` and ``n_phases`` default to 3.
    q_dy_dx : (3, 2) float array
        Wave-vectors in original-N pixel units, laid out as ``(qy, qx)``.
    pha_off_per_dir : (3,) array, optional
        Per-direction phase offsets in radians for demodulation. If
        ``None``, uses the ideal ``(0, 2pi/3, 4pi/3)`` phase set per
        direction (i.e. assumes the simulator's nominal phase plan).
    mu_rel : float
        Wiener regularisation, expressed as a fraction of
        ``max(sum_e |H_e|^2)``. Defaults to ``1e-3``.
    zernike_coeffs : dict, optional
        Optional aberration model: ``{j_noll: coeff_in_waves}``. Used to
        build a Zernike-augmented pupil for ``H_otf_2x``. If omitted the
        OTF is the diffraction-limited circular pupil.
    support_thresh_rel : float
        Hard support threshold relative to ``max(sum_e |H_e|^2)``. Pixels
        with weaker total OTF² coverage are zeroed in ``Y`` before fusion.
        Only used by the legacy (``modulation_per_dir is None``) path.
    modulation_per_dir : (3,) array, optional
        Per-direction SIM modulation depth ``m_theta`` (= ``|alpha_+| +
        |alpha_-|`` from PCVP). When given, CORA uses the *generalized*
        Wiener filter that weights each band's OTF by its modulation
        amplitude ``c_e`` (``c_0 = 1`` for the centre band, ``c_±1 =
        m_theta/2`` for the sidebands)::

            S = sum_e conj(c_e H_e) Y_e / (sum_e |c_e H_e|^2 + w^2)

        This is the physically correct recombination: the demodulated
        sidebands come out scaled by ``c_e`` (the ``e^{±iφ}`` phase is
        removed by ``pha_off_per_dir`` but the ``m/2`` amplitude is not),
        so the legacy ``c_e = 1`` fusion under-weights the SR-extension
        bands and leaves amplitude steps at band-overlap seams — the source
        of the hexagonal honeycomb / ringing artifacts. With ``c_e`` folded
        in, the merged spectrum rolls off smoothly across the detection
        cutoff and the honeycomb disappears. The hard support mask is
        dropped on this path (the Wiener ``w^2`` regularises unsupported
        frequencies smoothly instead of with a hard edge). ``w^2 = mu_rel *
        max(sum_e |c_e H_e|^2)``. If ``None`` the legacy behaviour is kept
        exactly (back-compat for the HiFi-records and z-stack callers).

    Returns
    -------
    image : (2H, 2W) float array
        Reconstructed image, clipped at 0 and scaled so ``max == 255``.
    """
    stack = np.asarray(stack, dtype=np.float64)
    if stack.ndim != 3:
        raise ValueError(f"stack must be (F,H,W); got {stack.shape}.")
    n_frames, N_h, N_w = stack.shape
    if N_h != N_w:
        raise ValueError("CORA expects square frames.")
    n_angles = int(meta.get("n_angles", 3))
    n_phases = int(meta.get("n_phases", 3))
    if (n_frames, n_angles, n_phases) != (9, 3, 3):
        raise ValueError("CORA requires 3 angles x 3 phases (9 frames).")

    H, W = N_h, N_w
    H2, W2 = 2 * H, 2 * W
    dx_m = float(meta["dx"])
    NA = float(meta["NA_det"])
    lambda_em_m = float(meta["lambda_em"])

    q = np.asarray(q_dy_dx, dtype=np.float64)
    if q.shape != (n_angles, 2):
        raise ValueError(f"q_dy_dx must have shape (3, 2); got {q.shape}.")

    # ---- 1. Demodulation on native grid ------------------------------------
    if pha_off_per_dir is None:
        phases_per_dir = np.tile(
            np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]), (3, 1)
        )
    else:
        ph0 = np.asarray(pha_off_per_dir, dtype=np.float64).ravel()
        if ph0.size != 3:
            raise ValueError("pha_off_per_dir must be length 3.")
        # 3-step plan with per-direction phase offset
        phases_per_dir = np.stack(
            [ph0[d] + np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
             for d in range(3)],
            axis=0,
        )
    bands_native, _ = demodulate_3dirs_3phases(
        stack, phases_per_dir=phases_per_dir, assume_in_spatial=True,
    )

    # ---- 2-3. Embed in 2x and shift bands to SR positions ------------------
    Y = _make_band_dict_2x(bands_native, q, H2, W2)

    # ---- 4. Build calibrated OTF on 2x grid --------------------------------
    zdict = dict(zernike_coeffs) if zernike_coeffs else {}
    P, _, _, _ = build_pupil(H2, W2, dx_m / 2.0, NA, lambda_em_m, zdict)
    H_otf_2x, _ = otf_from_pupil(P)
    H_otf_2x = np.real(H_otf_2x).astype(np.float64)

    # ---- 5. Per-band OTFs --------------------------------------------------
    H_e = _compute_H_e_maps(H_otf_2x, q)

    if modulation_per_dir is not None:
        # ---- 6'-7'. Generalized (modulation-weighted) Wiener fusion --------
        # Each demodulated band measures  Y_e = c_e * O * H_e (+ noise), with
        # c_0 = 1 (centre) and c_±1 = m_theta/2 (sidebands). The MMSE estimate
        # of O is the generalized Wiener filter with effective OTF G_e=c_e*H_e:
        #     S = sum_e conj(G_e) Y_e / (sum_e |G_e|^2 + w^2).
        m_arr = np.asarray(modulation_per_dir, dtype=np.float64).ravel()
        if m_arr.size != n_angles:
            raise ValueError("modulation_per_dir must have length n_angles (3).")
        c_e: Dict[Tuple[int, int], float] = {}
        for theta in range(n_angles):
            c_e[(theta, 0)] = 1.0
            c_e[(theta, +1)] = 0.5 * float(m_arr[theta])
            c_e[(theta, -1)] = 0.5 * float(m_arr[theta])
        G_e = {e: c_e[e] * H_e[e] for e in H_e}
        Ge_pow = {e: np.abs(G_e[e]) ** 2 for e in G_e}
        sup = np.zeros((H2, W2), dtype=np.float64)
        for v in Ge_pow.values():
            sup += v
        mask_sup = sup > float(support_thresh_rel) * float(np.max(sup))
        w2 = float(mu_rel) * float(np.max(sup))
        numer = np.zeros((H2, W2), dtype=np.complex128)
        denom = np.zeros((H2, W2), dtype=np.float64)
        for e in Y:
            numer += np.conj(G_e[e]) * Y[e]
            denom += Ge_pow[e]
        S = numer / (denom + w2)
    else:
        # ---- 6. Union support mask (legacy path) ---------------------------
        He_pow = {e: np.abs(H_e[e]) ** 2 for e in H_e}
        sup = np.zeros((H2, W2), dtype=np.float64)
        for v in He_pow.values():
            sup += v
        thresh = float(support_thresh_rel) * float(np.max(sup))
        mask_sup = sup > thresh
        for k in list(Y.keys()):
            Y[k] = Y[k] * mask_sup

        # ---- 7. Complex Wiener fusion (legacy path) ------------------------
        denom_norm = np.maximum(sup, 1e-12)
        W_e = {e: He_pow[e] / denom_norm for e in He_pow}
        mu = float(mu_rel) * float(np.max(sup))

        numer = np.zeros((H2, W2), dtype=np.complex128)
        denom = np.zeros((H2, W2), dtype=np.float64)
        for e in Y:
            He = H_e[e]
            We = W_e[e]
            Ye = Y[e]
            denom += We * (np.abs(He) ** 2 + mu)
            numer += We * np.conj(He) * Ye
        S = numer / np.maximum(denom, 1e-12)

    # ---- 8. Inverse FFT and normalise --------------------------------------
    img = np.real(ifft2c(S))
    img = np.where(img < 0.0, 0.0, img)
    m = float(np.max(img))
    if m > 0.0:
        img = 255.0 * img / m
    img = np.ascontiguousarray(img, dtype=np.float64)
    if return_intermediates:
        Y_sum = np.zeros((H2, W2), dtype=np.complex128)
        for e in Y:
            Y_sum = Y_sum + Y[e]
        return img, {
            "Y_sum":  np.ascontiguousarray(Y_sum),
            "S":      np.ascontiguousarray(S),
            "sup":    np.ascontiguousarray(sup.astype(np.float64)),
            "mask_sup": np.ascontiguousarray(mask_sup.astype(np.float64)),
        }
    return img
