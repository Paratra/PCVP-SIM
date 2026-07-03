"""Noise sweep experiment for the paper figure.

For each (seed, dBW) pair we
  1. generate a clean microtubules 2D-SIM stack via ``vpsim.simulate_stack``
     (256x256 default, NA=0.8, lambda_em=525 nm, dx=135 nm, no Poisson, no
     bg noise),
  2. normalise the clean stack to peak 255 so the added noise matches the
     PCASIM / demo-figure convention (``wgn`` on uint8-scale images),
  3. add Gaussian WGN with sigma = 10^(dBW/20) (MATLAB ``wgn(H,W,dBW,'dBW',1)``),
  4. evaluate three quantities, each on its own method allowlist:

       * wave-vector ``q``:  PCVP, COR, PCA, FlexSIM
       * SIM phase:          PCVP, IRT, POP, ACR
       * modulation depth:   PCVP only

     ``POP``, ``ACR``, ``IRT`` are integer-pixel on ``q`` so their q output
     is NOT used here; instead they receive ``q`` from COR and only their
     **native phase pipeline** is run.  PCVP's phase / modulation come from
     its own ``α_+`` / ``α_-`` closed-form scalars (the QC payload from
     ``vpsim.vp_estimator_ev.estimate_q_vp_ev``).

  5. compute errors against ground truth derived directly from ``meta``:

       * ``q_true`` from ``k_illum_cpm`` and ``thetas_rad``,
       * ``phase_gt`` from ``phase_offset_per_dir_rad`` plus the centered-
         grid → 0-based-corner convention shift ``π·(qx + qy)``,
       * ``mod_gt = meta["contrast"]``.

     A canonical "-φ_corner" convention is enforced (the convention that
     COR/POP/ACR/PCVP naturally report); IRT's ``+φ_corner`` output is
     sign-flipped before comparison.  Note: IRT samples the recombined
     spectrum at the -q peak where ``dck(-q) ∝ e^{iφ}·O(-2q)`` — for
     phantoms with small or sign-flipping ``O(2q)``, IRT's phase has a
     known ±π ambiguity that is NOT corrected here.

Output file
-----------
``runs/noise_sweep.json`` contains:
    {
      "config":   { ... imaging / sweep params ... },
      "dBW_list": [...],
      "seeds":    [...],
      "methods_q":     [...],   # methods evaluated for q error
      "methods_phase": [...],   # methods evaluated for phase error
      "methods_mod":   [...],   # methods evaluated for mod error
      "records":  [ {seed, dBW, method,
                     err_per_dir_pix, err_mean_pix,
                     phase_err_*, mod_err_*, ...}, ... ]
    }

Each record's per-quantity fields are NaN when the method is not in the
corresponding allowlist (so plot scripts can ``dropna`` without losing
records).

Reproducibility: the obj_seed controls the microtubule phantom, and the
noise RNG is keyed on (seed * 1000 + dBW) so re-running gives bit-exact
results.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vpsim import SimParams, simulate_stack, estimate_q_vp
from vpsim.recon import demodulate_3dirs_3phases
from vpsim.fft_utils import build_pupil, otf_from_pupil
from vpsim.vp_estimator_ev import estimate_q_vp_ev
from baselines import run_baseline
from baselines.matlab_ports import (
    build_matlab_param,
    fft2d as _fft2d,
    separate_bands as _separate_bands,
    get_peak as _get_peak,
    otf_to_vector as _otf_to_vector,
    nfourier_shift as _nfourier_shift,
)


# ---------------------------------------------------------------------------
# Sweep configuration
# ---------------------------------------------------------------------------

H = W = 256                              # override via --H / --W
DBW_LIST = list(range(10, 51, 2))        # 21 noise levels: 10, 12, ..., 50
SEEDS = list(range(10))                  # 10 seeds per noise level

# ---------------------------------------------------------------------------
# Per-quantity method allowlists.
#
# A method appears in a given list only if its output for that quantity is
# meaningful for the comparison we want to make:
#
# * ``METHODS_Q``     — sub-pixel wave-vector estimators.  POP/ACR/IRT are
#                       deliberately EXCLUDED because they return integer-
#                       pixel ``q`` (which lands on the ~0.71 px pixel-
#                       quantisation floor and would dominate the plot).
#
# * ``METHODS_PHASE`` — phase estimators.  POP/ACR/IRT need a ``q`` input
#                       before they can extract phase; we feed them COR's
#                       sub-pixel ``q`` (NOT their own integer argmax) so
#                       any phase-error differences are due to each method's
#                       *phase pipeline* alone, not their q quantisation.
#                       PCVP uses its own ``α_+`` from the EVP-SIM closed
#                       form.
#
# * ``METHODS_MOD``   — modulation depth.  Only PCVP exposes a meaningful
#                       per-direction modulation estimate; the integer-q
#                       methods do not.  Ground truth comes directly from
#                       ``meta["contrast"]``.
# ---------------------------------------------------------------------------
METHODS_Q     = ["pcvp", "cor", "pca", "flexsim"]
METHODS_PHASE = ["pcvp", "irt", "pop", "acr"]
METHODS_MOD   = ["pcvp"]
# All distinct method keys we touch.  ``cor`` is added here even if it's
# not in METHODS_Q, because POP/ACR/IRT phase extraction always needs a
# COR q.  ``pcvp`` is always run via its lower-level entry point so we get
# the QC payload (``α_+``, ``α_-``) for phase / modulation extraction.
METHODS = sorted(
    set(METHODS_Q) | set(METHODS_PHASE) | set(METHODS_MOD) | {"cor"}
)

BASE_PARAMS = dict(
    dx=135e-9,
    lambda_ex=525e-9, lambda_em=525e-9,
    NA_illum=0.8, NA_det=0.8,
    eta=0.85,
    n_angles=3, n_phases=3,
    Iph=5000.0, contrast=0.9,
    phantom="microtubules",
    add_poisson=False,                    # deliberately off -- pure Gaussian
    background=0.0,                       # also off; noise is the only source
)

PEAK_NORMALISATION = 255.0                # match PCASIM uint8 scale


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def wgn(shape, dBW: float, rng: np.random.Generator) -> np.ndarray:
    """MATLAB ``wgn(m, n, power, 1, 'dBW')`` for a real signal, unit impedance.

    Power P = 10^(dBW/10) W.  For real AWGN with unit impedance, variance = P,
    so sigma = sqrt(P) = 10^(dBW/20).
    """
    sigma = 10.0 ** (float(dBW) / 20.0)
    return rng.normal(0.0, sigma, size=shape).astype(np.float64)


def q_true_from_meta(meta: Dict[str, Any]) -> np.ndarray:
    """Ground-truth wave-vectors in pixel units, matching ``benchmarks.runner``."""
    H_ = int(meta["H"]); W_ = int(meta["W"]); dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k * np.sin(th) * H_ * dx, k * np.cos(th) * W_ * dx], axis=-1)


def _run_vp_native(stack: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """VP native (stage1+2 + sub-pixel on by default, NO A1 / A2)."""
    h = int(meta["H"]); w = int(meta["W"])
    P, *_ = build_pupil(h, w, float(meta["dx"]),
                         float(meta["NA_det"]), float(meta["lambda_em"]),
                         dict(meta.get("zernike_coeffs", {}) or {}))
    OTF, _ = otf_from_pupil(P)
    n_a = int(meta.get("n_angles", 3))
    n_p = int(meta.get("n_phases", 3))
    s3 = np.asarray(stack, dtype=np.float64).reshape(n_a, n_p, h, w)
    bands, _ = demodulate_3dirs_3phases(s3, assume_in_spatial=True)
    q, _ = estimate_q_vp(bands, OTF)
    return q


def run_one_method(name: str, stack: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    if name == "vp":
        return _run_vp_native(stack, meta)
    return run_baseline(name, stack, meta)


def _build_shared_extractor_param(meta: Dict[str, Any]):
    """Build the MATLAB-style param struct used by the shared phase/mod
    extractor.  Cached per (H, dx, NA, lambda) combination to avoid
    re-constructing the OTF provider for every estimator call.
    """
    H = int(meta["H"])
    key = (H,
           float(meta["dx"]),
           float(meta["NA_det"]),
           float(meta["lambda_em"]))
    cache = _build_shared_extractor_param._cache  # type: ignore[attr-defined]
    if key not in cache:
        cache[key] = build_matlab_param(
            img_size=H,
            microns_per_pixel=float(meta["dx"]) * 1e6,
            na=float(meta["NA_det"]),
            lambda_um=float(meta["lambda_em"]) * 1e6,
            nr_dirs=int(meta.get("n_angles", 3)),
            nr_phases=int(meta.get("n_phases", 3)),
        )
    return cache[key]
_build_shared_extractor_param._cache = {}  # type: ignore[attr-defined]


def extract_phase_mod_at_q(stack: np.ndarray, meta: Dict[str, Any],
                            q_est: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shared phase / modulation extractor.

    For each direction, compute the complex modulation coefficient via
    ``baselines.matlab_ports.get_peak`` at the method's estimated q.
    Returns (phase_est_rad, mod_est) each of shape (n_angles,).

    Sign convention matches PCASIM's ``estimate_cor``::
        phase_est[a]    = -angle(alpha_plus)
        mod_est[a]      = 2 * |alpha_plus|

    ``get_peak`` is called with ``kx = -q_x, ky = -q_y`` so that B+ is
    shifted from +q to 0 in frequency, yielding the inner product
    proportional to ``0.5 * contrast * exp(i * phi_per_dir)``.

    The stack is *not* edge-faded / Lucy-deconvolved before FFT here; the
    extractor operates on the raw (peak-normalised + Gaussian-noised) stack
    so that the measurement is a deterministic function of (stack, q_est)
    only.  Each method still does its own preprocessing internally before
    producing q_est.
    """
    param = _build_shared_extractor_param(meta)
    H = int(meta["H"])
    n_a = int(meta.get("n_angles", 3))
    n_p = int(meta.get("n_phases", 3))

    stack_f64 = np.asarray(stack, dtype=np.float64).reshape(n_a * n_p, H, H)
    n_frames = n_a * n_p
    ii_raw_fft = np.zeros((H, H, n_frames), dtype=np.complex128)
    for i in range(n_frames):
        ii_raw_fft[:, :, i] = _fft2d(stack_f64[i])

    phase_est = np.zeros(n_a, dtype=np.float64)
    mod_est   = np.zeros(n_a, dtype=np.float64)
    q = np.asarray(q_est, dtype=np.float64)
    for a in range(n_a):
        spectrum = _separate_bands(
            ii_raw_fft[:, :, a * n_p:(a + 1) * n_p],
            pha_off=0.0, bands=param.nr_bands, fac=param.fac,
        )
        if not np.all(np.isfinite(q[a])):
            phase_est[a] = float("nan")
            mod_est[a] = float("nan")
            continue
        qy = float(q[a, 0])
        qx = float(q[a, 1])
        try:
            alpha = _get_peak(
                band0=spectrum[:, :, 0],
                band1=spectrum[:, :, 1],
                bn0=1, bn1=2,
                otf=param.otf_provider,
                kx=-qx, ky=-qy,              # align +q sideband to DC
                weight_limit=0.05,
            )
        except Exception:
            phase_est[a] = float("nan")
            mod_est[a] = float("nan")
            continue
        phase_est[a] = -float(np.angle(alpha))
        mod_est[a]   = 2.0 * float(abs(alpha))
    return phase_est, mod_est


def _wrap_to_pi(x: np.ndarray) -> np.ndarray:
    """Wrap radians to [-pi, pi]."""
    return (np.asarray(x) + np.pi) % (2.0 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# Native per-method phase extractors and PCVP runner with QC
# ---------------------------------------------------------------------------

def _pcvp_with_qc(stack: np.ndarray, meta: Dict[str, Any]):
    """Run PCVP via the low-level EVP-SIM entry point so we get the QC
    payload (``α_+`` / ``α_-`` per direction) needed for phase / modulation.

    Mirrors ``baselines.api::_baseline_vp_ev_free`` (the wrapper behind the
    ``pcvp`` registry key) but returns ``(q, qc_dict)`` instead of just q.
    """
    h = int(meta["H"]); w = int(meta["W"])
    P, *_ = build_pupil(h, w, float(meta["dx"]),
                         float(meta["NA_det"]), float(meta["lambda_em"]),
                         dict(meta.get("zernike_coeffs", {}) or {}))
    OTF, _ = otf_from_pupil(P)
    n_a = int(meta.get("n_angles", 3))
    n_p = int(meta.get("n_phases", 3))
    s3 = np.asarray(stack, dtype=np.float64).reshape(n_a, n_p, h, w)
    phases = meta.get("phases_rad", None)
    if phases is not None:
        bands, _ = demodulate_3dirs_3phases(
            s3, phases_per_dir=np.asarray(phases), assume_in_spatial=True,
        )
    else:
        bands, _ = demodulate_3dirs_3phases(s3, assume_in_spatial=True)

    cfg = dict(
        objective="free_coherence",
        top_k=1,
        annular_prior=True,
        q_band_px=20.0,
        gamma_schedule=(0.0,),
        scale_weights=(1.0,),
        wiener_rel=1e-2,
        min_overlap_frac=0.20,
        require_negative_hessian=True,
    )
    if all(k in meta for k in ("eta", "NA_illum", "lambda_ex", "dx", "H")):
        try:
            q_exp = (
                float(meta["eta"]) * 2.0 * float(meta["NA_illum"]) / float(meta["lambda_ex"])
                * float(meta["dx"]) * float(meta["H"])
            )
            if np.isfinite(q_exp) and q_exp > 0:
                cfg["q_expected_px"] = float(q_exp)
        except Exception:
            pass
    q, qc = estimate_q_vp_ev(bands, OTF, **cfg)
    return np.asarray(q, dtype=np.float64), qc


def extract_phase_pcvp_native(qc: Dict[int, Any], n_a: int) -> np.ndarray:
    """PCVP's NATIVE phase from its per-direction ``α_+``.

    Sign convention follows the closed-form VP regression: ``α_+`` carries
    ``e^{+iφ_corner}``, so ``phase = -angle(α_+)`` ≡ ``-φ_corner``.

    NOTE: PCVP's ``α_+`` magnitude is NOT calibrated to the SIM contrast
    (the Wiener proxy weighting in PCVP produces a smaller-than-``c/2``
    sideband scalar in general).  Use :func:`extract_mod_pcvp_calibrated`
    when you need a modulation-depth estimate comparable to
    ``meta["contrast"]``.
    """
    phase = np.full(n_a, np.nan, dtype=np.float64)
    for a in range(n_a):
        est = qc.get(a, None) if isinstance(qc, dict) else None
        if est is None:
            continue
        try:
            ap = complex(getattr(est, "alpha_plus", 0.0 + 0.0j))
        except Exception:
            continue
        if not np.isfinite(abs(ap)):
            continue
        phase[a] = -float(np.angle(ap))
    return phase


def extract_mod_pcvp_calibrated(stack: np.ndarray, meta: Dict[str, Any],
                                  q_pcvp: np.ndarray) -> np.ndarray:
    """Modulation depth at PCVP's q via the shared ``get_peak`` extractor.

    Returns ``2 · |α|`` per direction, where ``α`` comes from the
    OTF-divided common-region inner product (``baselines.matlab_ports.
    get_peak``).  This is the standard PCASIM/fairSIM-style modulation
    measurement, calibrated so the noiseless value approaches the SIM
    contrast ``c`` rather than the un-normalised ``c/2`` returned by
    PCVP's internal Wiener-proxy ``α_+``.
    """
    _, mod = extract_phase_mod_at_q(stack, meta, q_pcvp)
    return mod


def _fft_each_frame(stack: np.ndarray, n_frames: int, H: int) -> np.ndarray:
    """FFT every frame in the (n_frames, H, H) stack (no preprocessing)."""
    out = np.zeros((H, H, n_frames), dtype=np.complex128)
    for i in range(n_frames):
        out[:, :, i] = _fft2d(stack[i])
    return out


def extract_phase_pop_at_q(stack: np.ndarray, meta: Dict[str, Any],
                            q: np.ndarray) -> np.ndarray:
    """POP's native phase extraction with caller-supplied q.

    Replicates the phase-extraction block of
    ``baselines.matlab_ports.estimate_pop`` but bypasses POP's own integer-
    pixel argmax — the ``-q`` peak location is computed from ``q`` directly
    (rounded to the nearest integer pixel because POP indexes ``tempfft``
    by integer coordinates).  Returns ``phase[d] = angle(FFT(I[d, 0])[-q])``.

    In the analytical decomposition this equals ``-φ_corner`` (matches the
    canonical sign convention).
    """
    H = int(meta["H"])
    n_a = int(meta.get("n_angles", 3))
    n_p = int(meta.get("n_phases", 3))
    stack_f64 = np.asarray(stack, dtype=np.float64).reshape(n_a * n_p, H, H)
    ii_raw_fft = _fft_each_frame(stack_f64, n_a * n_p, H)
    c = H / 2.0  # 0-based centre (matches matlab_ports._center_0based)

    phase = np.full(n_a, np.nan, dtype=np.float64)
    for a in range(n_a):
        if not np.all(np.isfinite(q[a])):
            continue
        pop_y = int(round(c - float(q[a, 0])))
        pop_x = int(round(c - float(q[a, 1])))
        if not (0 <= pop_y < H and 0 <= pop_x < H):
            continue
        tempfft = ii_raw_fft[:, :, a * n_p]
        phase[a] = float(np.angle(tempfft[pop_y, pop_x]))
    return phase


def extract_phase_acr_at_q(stack: np.ndarray, meta: Dict[str, Any],
                            q: np.ndarray) -> np.ndarray:
    """ACR's native phase extraction with caller-supplied q.

    Replicates the phase-extraction block of
    ``baselines.matlab_ports.estimate_acr``.  ``nfourier_shift`` accepts a
    sub-pixel shift via a spatial phase ramp, so q is NOT rounded.

    In the analytical decomposition this equals ``-φ_corner`` (matches the
    canonical sign convention).
    """
    param = _build_shared_extractor_param(meta)
    H = int(meta["H"])
    n_a = int(meta.get("n_angles", 3))
    n_p = int(meta.get("n_phases", 3))
    stack_f64 = np.asarray(stack, dtype=np.float64).reshape(n_a * n_p, H, H)
    ii_raw_fft = _fft_each_frame(stack_f64, n_a * n_p, H)

    phase = np.full(n_a, np.nan, dtype=np.float64)
    for a in range(n_a):
        if not np.all(np.isfinite(q[a])):
            continue
        tempfft = ii_raw_fft[:, :, a * n_p]
        try:
            acr_temp = _otf_to_vector(
                vec=tempfft, otf=param.otf_provider,
                band=1, kx=0.0, ky=0.0, use_att=1, write=0,
            )
            acr_temp2 = _nfourier_shift(
                acr_temp, kx=float(q[a, 1]), ky=float(q[a, 0]),
            )
        except Exception:
            continue
        acr_cor = acr_temp * np.conj(acr_temp2)
        phase[a] = -float(np.angle(np.sum(acr_cor)))
    return phase


def extract_phase_irt_at_q(stack: np.ndarray, meta: Dict[str, Any],
                            q: np.ndarray) -> np.ndarray:
    """IRT's native phase extraction with caller-supplied q.

    Replicates the phase-extraction block of
    ``baselines.matlab_ports.estimate_irt``: linearly recombine the three
    raw frames per direction with ``[1, e^{-i 2π/3}, e^{+i 2π/3}]``, FFT
    the result, and sample at the rounded ``-q`` peak location.

    **In the analytical decomposition this equals ``+φ_corner``**, so the
    caller MUST sign-flip the result to align with the canonical
    ``-φ_corner`` convention used by COR/POP/ACR/PCVP.  Additionally, the
    sampled value is ``∝ e^{iφ_corner} · O(-2q)``, so phantoms with small
    or sign-flipping ``O(2q)`` give IRT a ±π ambiguity that this function
    does NOT correct.
    """
    H = int(meta["H"])
    n_a = int(meta.get("n_angles", 3))
    n_p = int(meta.get("n_phases", 3))
    stack_f64 = np.asarray(stack, dtype=np.float64).reshape(n_a, n_p, H, H)
    c = H / 2.0

    phase = np.full(n_a, np.nan, dtype=np.float64)
    for a in range(n_a):
        if not np.all(np.isfinite(q[a])):
            continue
        frames = stack_f64[a]
        dcr = (
            frames[0]
            + frames[1] * np.exp(-1j * (2.0 * np.pi / 3.0))
            + frames[2] * np.exp(1j * (2.0 * np.pi / 3.0))
        )
        dck = _fft2d(dcr)
        pop_y = int(round(c - float(q[a, 0])))
        pop_x = int(round(c - float(q[a, 1])))
        if not (0 <= pop_y < H and 0 <= pop_x < H):
            continue
        phase[a] = float(np.angle(dck[pop_y, pop_x]))
    return phase


# ---------------------------------------------------------------------------
# Analytical ground-truth phase / modulation from meta
# ---------------------------------------------------------------------------

def gt_phase_canonical(meta: Dict[str, Any], q_true: np.ndarray,
                        n_a: int) -> np.ndarray:
    """Ground-truth illumination phase per direction in the canonical
    ``-φ_corner`` convention (the convention emitted by COR / POP / ACR /
    PCVP — and by IRT *after* a sign flip).

    Forward model uses a centred space grid:
        ``illum(r) = 1 + c·cos(2π·k·r + φ_meta)``,  r ∈ [-H/2, +H/2)·dx.
    Methods extract phase in the 0-based corner grid:
        ``illum(r') = 1 + c·cos(2π·k·r' + φ_corner)``,  r' ∈ [0, H)·dx,
    where ``φ_corner = φ_meta − π·(qx + qy)``.

    All methods that compute ``α_+`` via a closed-form ``-angle`` on a
    cross-correlation of B+ shifted to DC against B0 then report
    ``-φ_corner``; POP / ACR achieve the same by direct algebraic
    construction.  Returning that canonical value here lets the caller
    compute ``phase_err = wrap_to_pi(phase_est − gt)`` with no per-method
    sign juggling (except IRT, which is sign-flipped at the caller).
    """
    phi_meta = np.asarray(
        meta.get("phase_offset_per_dir_rad", [0.0] * n_a), dtype=np.float64,
    )
    if phi_meta.size < n_a:
        phi_meta = np.zeros(n_a, dtype=np.float64)
    # canonical = -(phi_meta - π·(qx + qy)) = π·(qx + qy) - phi_meta
    return _wrap_to_pi(
        np.pi * (q_true[:, 0] + q_true[:, 1]) - phi_meta[:n_a]
    )


def gt_modulation(meta: Dict[str, Any], n_a: int) -> np.ndarray:
    """Ground-truth per-direction modulation depth = ``meta["contrast"]``.

    PCVP's ``mod_est = |α_+| + |α_-|`` is expected to approach this value
    on noiseless data (the two sidebands each carry ``contrast/2``).
    """
    return np.full(n_a, float(meta.get("contrast", 1.0)), dtype=np.float64)


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------

def _nan_q(n_a: int) -> np.ndarray:
    return np.full((n_a, 2), np.nan, dtype=np.float64)


def _phase_for_method(m: str,
                       stack: np.ndarray, meta: Dict[str, Any],
                       q_cor: np.ndarray,
                       qc_pcvp,
                       n_a: int) -> np.ndarray:
    """Return per-direction phase estimate for one of the phase-list methods.

    POP / ACR / IRT use COR's sub-pixel q as their q input (not their own
    integer argmax).  IRT is sign-flipped from its native ``+φ_corner``
    output to the canonical ``-φ_corner`` convention.  PCVP reads its α_+
    directly from the QC payload.
    """
    if m == "pcvp":
        if qc_pcvp is None:
            return np.full(n_a, np.nan, dtype=np.float64)
        return extract_phase_pcvp_native(qc_pcvp, n_a)
    if not np.all(np.isfinite(q_cor)):
        return np.full(n_a, np.nan, dtype=np.float64)
    if m == "pop":
        return extract_phase_pop_at_q(stack, meta, q_cor)
    if m == "acr":
        return extract_phase_acr_at_q(stack, meta, q_cor)
    if m == "irt":
        # IRT reports +φ_corner; canonical is -φ_corner.
        return -extract_phase_irt_at_q(stack, meta, q_cor)
    return np.full(n_a, np.nan, dtype=np.float64)


def run(
    seeds=SEEDS,
    dBW_list=DBW_LIST,
    methods=METHODS,
    methods_q=None,
    methods_phase=None,
    methods_mod=None,
    out_path: str | None = None,
    verbose: bool = True,
    H: int = H,
    W: int = W,
) -> Dict[str, Any]:
    out_path = out_path or os.path.join(_ROOT, "runs", "noise_sweep.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    m_q     = list(methods_q     if methods_q     is not None else METHODS_Q)
    m_phase = list(methods_phase if methods_phase is not None else METHODS_PHASE)
    m_mod   = list(methods_mod   if methods_mod   is not None else METHODS_MOD)

    # Union of all methods we evaluate, plus COR if any of POP/ACR/IRT is in
    # the phase list (they reuse COR's q).  PCVP is always handled via its
    # own low-level entry point so it doesn't need a separate run_baseline.
    methods_active = sorted(
        set(m_q) | set(m_phase) | set(m_mod)
        | ({"cor"} if any(x in m_phase for x in ("pop", "acr", "irt")) else set())
    )
    if methods is not None and list(methods) != list(METHODS):
        # CLI override: use the user's explicit list, but still ensure COR
        # is run when phase extractors need it.
        methods_active = sorted(
            set(methods)
            | ({"cor"} if any(x in m_phase for x in ("pop", "acr", "irt")) else set())
        )

    records: List[Dict[str, Any]] = []
    t_start = time.time()

    n_a_default = int(BASE_PARAMS.get("n_angles", 3))

    for si, seed in enumerate(seeds):
        p = SimParams(**{**BASE_PARAMS, "H": int(H), "W": int(W),
                          "obj_seed": int(seed)})
        stack_clean, meta, *_ = simulate_stack(p)
        peak = float(np.max(np.abs(stack_clean)))
        if peak <= 0:
            raise RuntimeError(f"Empty clean stack for seed={seed}")
        stack_scaled = stack_clean * (PEAK_NORMALISATION / peak)
        q_true = q_true_from_meta(meta)
        n_a = int(meta.get("n_angles", n_a_default))

        # Analytical ground truth — derived from meta, no noiseless extraction.
        phase_gt_meta = gt_phase_canonical(meta, q_true, n_a)
        mod_gt        = gt_modulation(meta, n_a)

        # ----------------------------------------------------------------
        # Per-method noiseless phase reference (one-shot per seed).  Used
        # as an alternative GT to factor out each method's inherent
        # pixel-quantisation / fractional-q phase bias (POP / IRT have a
        # large per-direction systematic offset of ~40°-100° on this
        # phantom; PCVP / ACR have only ~1°-4°).  Records below store
        # phase errors against BOTH GTs so plot scripts can pick which
        # comparison to display.
        # ----------------------------------------------------------------
        phase_ref_noiseless: Dict[str, np.ndarray] = {}
        try:
            q_cor_clean = run_baseline("cor", stack_scaled, meta)
        except Exception:
            q_cor_clean = _nan_q(n_a)
        try:
            _, qc_pcvp_clean = _pcvp_with_qc(stack_scaled, meta)
        except Exception:
            qc_pcvp_clean = None
        for m in m_phase:
            try:
                phase_ref_noiseless[m] = _phase_for_method(
                    m, stack_scaled, meta, q_cor_clean, qc_pcvp_clean, n_a,
                )
            except Exception:
                phase_ref_noiseless[m] = np.full(n_a, np.nan, dtype=np.float64)

        # Per-seed noiseless modulation reference (PCVP only by default).
        # Stored as "noise-cancelling" GT alongside the analytical meta GT.
        mod_ref_noiseless: Dict[str, np.ndarray] = {}
        if "pcvp" in m_mod:
            try:
                mod_ref_noiseless["pcvp"] = extract_mod_pcvp_calibrated(
                    stack_scaled, meta, q_true,
                )
            except Exception:
                mod_ref_noiseless["pcvp"] = np.full(n_a, np.nan, dtype=np.float64)

        for di, dBW in enumerate(dBW_list):
            rng = np.random.default_rng(int(seed) * 1000 + int(dBW))
            noise = wgn(stack_scaled.shape, dBW, rng)
            stack_noisy = stack_scaled + noise

            # ---------------------------------------------------------------
            # Wave-vector estimation: run each method once.  Cache results so
            # we don't recompute when emitting records.
            # ---------------------------------------------------------------
            t_q0 = time.time()
            q_estimates: Dict[str, np.ndarray] = {}
            errors: Dict[str, str] = {}
            qc_pcvp = None

            for m in methods_active:
                t0 = time.time()
                try:
                    if m == "pcvp":
                        q_arr, qc_pcvp = _pcvp_with_qc(stack_noisy, meta)
                        q_estimates[m] = q_arr
                    elif m == "vp":
                        q_estimates[m] = _run_vp_native(stack_noisy, meta)
                    else:
                        q_estimates[m] = np.asarray(
                            run_baseline(m, stack_noisy, meta), dtype=np.float64,
                        )
                except Exception as e:
                    q_estimates[m] = _nan_q(n_a)
                    errors[m] = str(e)
                # per-method elapsed is tracked below via dt in the record loop

            t_q_total = time.time() - t_q0
            q_cor = q_estimates.get("cor", _nan_q(n_a))

            # ---------------------------------------------------------------
            # Emit one record per method, populating only the fields that
            # belong to the method's allowlist(s).
            # ---------------------------------------------------------------
            for m in methods_active:
                q_est_arr = q_estimates.get(m, _nan_q(n_a))

                # --- q error ---
                if m in m_q and np.all(np.isfinite(q_est_arr)):
                    err = np.linalg.norm(q_est_arr - q_true, axis=-1)
                    err_list = err.tolist()
                    err_mean = float(np.mean(err))
                else:
                    err_list = [float("nan")] * n_a
                    err_mean = float("nan")

                # --- phase ---
                if m in m_phase:
                    phase_est = _phase_for_method(
                        m, stack_noisy, meta, q_cor, qc_pcvp, n_a,
                    )
                    phase_err_meta = _wrap_to_pi(phase_est - phase_gt_meta)
                    ref = phase_ref_noiseless.get(
                        m, np.full(n_a, np.nan, dtype=np.float64),
                    )
                    phase_err_ref = _wrap_to_pi(phase_est - ref)
                    phase_err_deg_meta = np.degrees(phase_err_meta)
                    phase_err_deg_ref  = np.degrees(phase_err_ref)
                    phase_err_deg_mean_meta = float(np.nanmean(np.abs(phase_err_deg_meta)))
                    phase_err_deg_mean_ref  = float(np.nanmean(np.abs(phase_err_deg_ref)))
                else:
                    phase_est = np.full(n_a, np.nan, dtype=np.float64)
                    phase_err_meta = np.full(n_a, np.nan, dtype=np.float64)
                    phase_err_ref  = np.full(n_a, np.nan, dtype=np.float64)
                    phase_err_deg_meta = np.full(n_a, np.nan, dtype=np.float64)
                    phase_err_deg_ref  = np.full(n_a, np.nan, dtype=np.float64)
                    phase_err_deg_mean_meta = float("nan")
                    phase_err_deg_mean_ref  = float("nan")

                # --- modulation depth (PCVP only by default) ---
                # PCVP modulation uses the shared get_peak-based extractor
                # at PCVP's q (standard PCASIM/fairSIM-style ``2 · |α|``).
                # Two error definitions are stored:
                #   *_vs_meta: error vs ``meta["contrast"]`` — exposes
                #              any calibration mismatch between the
                #              extractor's ``2|α|`` and the true ``c``.
                #   *_vs_ref:  error vs the same extractor's output on
                #              the noiseless stack — cancels calibration
                #              mismatch and isolates noise sensitivity.
                if m in m_mod and m == "pcvp" and np.all(np.isfinite(q_est_arr)):
                    try:
                        mod_est = extract_mod_pcvp_calibrated(
                            stack_noisy, meta, q_est_arr,
                        )
                        mod_err_meta = mod_est - mod_gt
                        ref = mod_ref_noiseless.get(
                            "pcvp", np.full(n_a, np.nan, dtype=np.float64),
                        )
                        mod_err_ref = mod_est - ref
                        mod_err_abs_mean_meta = float(np.nanmean(np.abs(mod_err_meta)))
                        mod_err_abs_mean_ref  = float(np.nanmean(np.abs(mod_err_ref)))
                    except Exception:
                        mod_est = np.full(n_a, np.nan, dtype=np.float64)
                        mod_err_meta = np.full(n_a, np.nan, dtype=np.float64)
                        mod_err_ref  = np.full(n_a, np.nan, dtype=np.float64)
                        mod_err_abs_mean_meta = float("nan")
                        mod_err_abs_mean_ref  = float("nan")
                else:
                    mod_est = np.full(n_a, np.nan, dtype=np.float64)
                    mod_err_meta = np.full(n_a, np.nan, dtype=np.float64)
                    mod_err_ref  = np.full(n_a, np.nan, dtype=np.float64)
                    mod_err_abs_mean_meta = float("nan")
                    mod_err_abs_mean_ref  = float("nan")

                rec = {
                    "seed": int(seed),
                    "dBW": float(dBW),
                    "method": m,
                    "in_methods_q":     bool(m in m_q),
                    "in_methods_phase": bool(m in m_phase),
                    "in_methods_mod":   bool(m in m_mod),
                    "q_est":              q_est_arr.tolist(),
                    # Field names kept for backward compat with old plotters.
                    "err_per_dir_pix":    err_list,
                    "err_mean_pix":       err_mean,
                    # Phase: two GT definitions stored per record.
                    #   *_vs_meta:  analytical GT from meta + convention shift.
                    #              Captures absolute phase accuracy but includes
                    #              each method's inherent pixel-quantisation
                    #              bias (POP/IRT have 40-100° offsets on this
                    #              phantom; PCVP/ACR are sub-pixel and clean).
                    #   *_vs_ref:   error vs each method's noiseless self-ref,
                    #              computed once per seed.  Cancels quantisation
                    #              bias; isolates the noise-induced deviation.
                    "phase_gt_meta_rad":  phase_gt_meta.tolist(),
                    "phase_ref_rad":      phase_ref_noiseless.get(
                        m, np.full(n_a, np.nan)
                    ).tolist() if m in m_phase else [float("nan")] * n_a,
                    "phase_est_rad":             phase_est.tolist(),
                    "phase_err_rad":             phase_err_ref.tolist(),
                    "phase_err_deg":             phase_err_deg_ref.tolist(),
                    "phase_err_deg_mean":        phase_err_deg_mean_ref,
                    "phase_err_vs_meta_rad":     phase_err_meta.tolist(),
                    "phase_err_vs_meta_deg":     phase_err_deg_meta.tolist(),
                    "phase_err_vs_meta_deg_mean": phase_err_deg_mean_meta,
                    "phase_err_vs_ref_rad":      phase_err_ref.tolist(),
                    "phase_err_vs_ref_deg":      phase_err_deg_ref.tolist(),
                    "phase_err_vs_ref_deg_mean": phase_err_deg_mean_ref,
                    "mod_gt":             mod_gt.tolist(),
                    "mod_ref":            mod_ref_noiseless.get(
                        "pcvp", np.full(n_a, np.nan)
                    ).tolist() if (m in m_mod and m == "pcvp") else [float("nan")] * n_a,
                    "mod_est":                  mod_est.tolist(),
                    # Default "mod_err" matches the *_vs_ref convention.
                    "mod_err":                  mod_err_ref.tolist(),
                    "mod_err_abs_mean":         mod_err_abs_mean_ref,
                    "mod_err_vs_meta":          mod_err_meta.tolist(),
                    "mod_err_vs_meta_abs_mean": mod_err_abs_mean_meta,
                    "mod_err_vs_ref":           mod_err_ref.tolist(),
                    "mod_err_vs_ref_abs_mean":  mod_err_abs_mean_ref,
                    "status":             "error" if m in errors else "ok",
                }
                if m in errors:
                    rec["error"] = errors[m]
                records.append(rec)

                if verbose:
                    q_str  = f"q_err={err_mean:.4f}"      if m in m_q     else "q_err=  -   "
                    if m in m_phase:
                        ph_str = (f"ph_ref={phase_err_deg_mean_ref:6.2f}° "
                                   f"ph_abs={phase_err_deg_mean_meta:6.2f}°")
                    else:
                        ph_str = "ph_ref=   -    ph_abs=   -   "
                    md_str = (
                        f"m_ref={mod_err_abs_mean_ref:6.3f} m_abs={mod_err_abs_mean_meta:6.3f}"
                        if m in m_mod else "m_ref=   -    m_abs=   -   "
                    )
                    print(f"  seed={seed:2d}  dBW={dBW:4.0f}  {m:11s}  "
                          f"{q_str}  {ph_str}  {md_str}", flush=True)

        # Periodic intermediate save so a crash doesn't wipe progress.
        tmp = out_path + ".partial"
        with open(tmp, "w") as f:
            json.dump({"records": records}, f)

    elapsed = time.time() - t_start
    config = {
        "H": H, "W": W,
        "base_params": {k: v for k, v in BASE_PARAMS.items()
                         if not isinstance(v, np.ndarray)},
        "peak_normalisation": PEAK_NORMALISATION,
        "noise_model": "Gaussian WGN, sigma = 10^(dBW/20) on peak-normalised stack",
        "elapsed_s": elapsed,
        "n_records": len(records),
        "methods_q":     list(m_q),
        "methods_phase": list(m_phase),
        "methods_mod":   list(m_mod),
        "phase_gt_meta_source": "analytical: π·(qx+qy) - meta.phase_offset_per_dir_rad",
        "phase_ref_source":     "per-seed per-method native extraction on noiseless stack",
        "default_phase_err":    "phase_err_rad/deg/_mean == phase_err_vs_ref_* (noiseless-ref convention)",
        "mod_gt_source":        "meta['contrast'] (calibration mismatch with 2·|α| is exposed by mod_err_vs_meta_*)",
        "mod_ref_source":       "extract_mod_pcvp_calibrated on noiseless stack at q_true, per seed",
        "default_mod_err":      "mod_err / mod_err_abs_mean == mod_err_vs_ref_* (noiseless-ref convention)",
    }
    out = {
        "config": config,
        "dBW_list": list(map(float, dBW_list)),
        "seeds": list(map(int, seeds)),
        "methods":       list(methods_active),
        "methods_q":     list(m_q),
        "methods_phase": list(m_phase),
        "methods_mod":   list(m_mod),
        "records": records,
    }
    with open(out_path, "w") as f:
        json.dump(out, f)
    try:
        os.remove(out_path + ".partial")
    except OSError:
        pass
    print(f"[noise_sweep] wrote {out_path}  elapsed={elapsed:.1f}s  "
          f"n={len(records)}", flush=True)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="override seeds (default: 0..9)")
    ap.add_argument("--dBW", type=float, nargs="+", default=None,
                    help="override dBW list (default: 16..40 step 2)")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="override the full active method list "
                         "(union of methods_q/phase/mod)")
    ap.add_argument("--methods-q", nargs="+", default=None,
                    help=f"methods to evaluate for wave-vector error "
                         f"(default: {METHODS_Q})")
    ap.add_argument("--methods-phase", nargs="+", default=None,
                    help=f"methods to evaluate for phase error "
                         f"(default: {METHODS_PHASE})")
    ap.add_argument("--methods-mod", nargs="+", default=None,
                    help=f"methods to evaluate for modulation depth error "
                         f"(default: {METHODS_MOD})")
    ap.add_argument("--out", default=None, help="output JSON path")
    ap.add_argument("--H", type=int, default=H, help="image H (default 256)")
    ap.add_argument("--W", type=int, default=W, help="image W (default 256)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    run(
        seeds=args.seeds or SEEDS,
        dBW_list=args.dBW or DBW_LIST,
        methods=args.methods or METHODS,
        methods_q=args.methods_q,
        methods_phase=args.methods_phase,
        methods_mod=args.methods_mod,
        out_path=args.out,
        verbose=not args.quiet,
        H=int(args.H), W=int(args.W),
    )


if __name__ == "__main__":
    main()
