from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from vpsim.fft_utils import build_pupil, otf_from_pupil
from vpsim.recon import demodulate_3dirs_3phases, fourier_shift_spectrum, radial_map


def wrap_to_pi(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return (arr + np.pi) % (2.0 * np.pi) - np.pi


def circular_diff_deg(est_deg: np.ndarray, true_deg: np.ndarray) -> np.ndarray:
    est = np.asarray(est_deg, dtype=np.float64)
    true = np.asarray(true_deg, dtype=np.float64)
    return ((est - true + 180.0) % 360.0) - 180.0


def nanmean_or_nan(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return float("nan")
    return float(np.mean(arr[finite]))


def nanmax_or_nan(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return float("nan")
    return float(np.max(arr[finite]))


def q_to_param_arrays(q_dy_dx: np.ndarray, h: int, w: int, dx_m: float) -> Dict[str, np.ndarray]:
    q = np.asarray(q_dy_dx, dtype=np.float64)
    ky_cpm = q[:, 0] / (float(h) * float(dx_m))
    kx_cpm = q[:, 1] / (float(w) * float(dx_m))
    k_cpm = np.sqrt(kx_cpm**2 + ky_cpm**2)
    k_nm = np.where(k_cpm > 1e-30, 1e9 / k_cpm, np.inf)
    angle_deg = (np.degrees(np.arctan2(ky_cpm, kx_cpm)) + 360.0) % 360.0
    return {
        "kx_cpm": np.asarray(kx_cpm, dtype=np.float64),
        "ky_cpm": np.asarray(ky_cpm, dtype=np.float64),
        "k_cpm": np.asarray(k_cpm, dtype=np.float64),
        "k_nm": np.asarray(k_nm, dtype=np.float64),
        "angle_deg": np.asarray(angle_deg, dtype=np.float64),
    }


def phase_truth_from_meta(meta: Dict[str, Any], n_angles: int = 3) -> np.ndarray:
    if "phase_offset_per_dir_rad" in meta and meta["phase_offset_per_dir_rad"] is not None:
        arr = np.asarray(meta["phase_offset_per_dir_rad"], dtype=np.float64).reshape(-1)
        if arr.size >= int(n_angles):
            return arr[: int(n_angles)]
    if "phase0_per_dir_rad" in meta and meta["phase0_per_dir_rad"] is not None:
        arr = np.asarray(meta["phase0_per_dir_rad"], dtype=np.float64).reshape(-1)
        if arr.size >= int(n_angles):
            return arr[: int(n_angles)]
    if float(meta.get("phase_jitter_std", 0.0)) == 0.0:
        return np.zeros((int(n_angles),), dtype=np.float64)
    return np.full((int(n_angles),), np.nan, dtype=np.float64)


def modulation_truth_from_meta(meta: Dict[str, Any], n_angles: int = 3) -> np.ndarray:
    if "contrast" in meta and meta["contrast"] is not None:
        return np.full((int(n_angles),), float(meta["contrast"]), dtype=np.float64)
    return np.full((int(n_angles),), np.nan, dtype=np.float64)


def _circle_mask(shape: Tuple[int, int], frac: float = 0.98, inner_frac: float = 0.05) -> np.ndarray:
    h, w = int(shape[0]), int(shape[1])
    rad = radial_map((h, w))
    r_max = max(1.0, 0.5 * float(min(h, w)) * float(frac))
    mask = rad <= r_max
    if float(inner_frac) > 0.0:
        mask &= rad >= float(inner_frac) * r_max
    return mask


def _vp_project(u: np.ndarray, v: np.ndarray, w: np.ndarray, eps: float = 1e-12) -> Tuple[complex, float]:
    uu = float(np.sum(w * (np.abs(u) ** 2)))
    if uu <= eps:
        return 0.0 + 0.0j, 0.0
    uv = np.sum(w * np.conj(u) * v)
    alpha = uv / (uu + eps)
    vv = float(np.sum(w * (np.abs(v) ** 2)))
    rho = float(np.abs(uv) / np.sqrt((uu + eps) * (vv + eps))) if vv > 0.0 else 0.0
    return alpha, rho


@dataclass
class PhaseModContext:
    thetas: Tuple[int, ...]
    U_by_theta: Dict[int, np.ndarray]
    Vp_by_theta: Dict[int, np.ndarray]
    Vm_by_theta: Dict[int, np.ndarray]
    base_mask: np.ndarray
    weights: np.ndarray


def build_phase_mod_context(
    stack: np.ndarray,
    meta: Dict[str, Any],
    otf_amp_thresh: float = 0.05,
    wiener_rel: float = 1e-3,
    h_weight_power: float = 1.0,
    circle_frac: float = 0.98,
    inner_frac: float = 0.05,
) -> PhaseModContext:
    z = {int(k): float(v) for k, v in (meta.get("zernike_coeffs", {}) or {}).items()}
    p, _, _, _ = build_pupil(
        int(meta["H"]),
        int(meta["W"]),
        float(meta["dx"]),
        float(meta["NA_det"]),
        float(meta["lambda_em"]),
        z,
    )
    otf, _ = otf_from_pupil(p)
    bands, _ = demodulate_3dirs_3phases(np.asarray(stack, dtype=np.float64), assume_in_spatial=True)
    thetas = tuple(sorted({int(k[0]) for k in bands.keys()}))

    h = np.asarray(otf, dtype=np.complex128)
    habs = np.abs(h)
    hmax = float(np.max(habs)) + 1e-30
    mask_otf = habs > (float(otf_amp_thresh) * hmax)

    base_mask = _circle_mask(h.shape, frac=float(circle_frac), inner_frac=float(inner_frac)) & mask_otf
    habs2 = (habs**2).astype(np.float64)
    lam_reg = float(max(0.0, float(wiener_rel)) * float(np.max(habs2)))
    denom = habs2 + lam_reg + 1e-30
    hconj = np.conj(h)

    hgain = np.where(habs2 + lam_reg > 0.0, habs2 / (habs2 + lam_reg), 0.0)
    weights = (hgain ** float(h_weight_power)) * base_mask.astype(np.float64)
    weights = np.asarray(weights, dtype=np.float64)

    u_by_theta: Dict[int, np.ndarray] = {}
    vp_by_theta: Dict[int, np.ndarray] = {}
    vm_by_theta: Dict[int, np.ndarray] = {}
    for theta in thetas:
        b0 = np.asarray(bands[(theta, 0)], dtype=np.complex128)
        bp = np.asarray(bands[(theta, +1)], dtype=np.complex128)
        bm = np.asarray(bands[(theta, -1)], dtype=np.complex128)
        u = np.zeros_like(b0)
        vp = np.zeros_like(bp)
        vm = np.zeros_like(bm)
        u[mask_otf] = (b0[mask_otf] * hconj[mask_otf]) / denom[mask_otf]
        vp[mask_otf] = (bp[mask_otf] * hconj[mask_otf]) / denom[mask_otf]
        vm[mask_otf] = (bm[mask_otf] * hconj[mask_otf]) / denom[mask_otf]
        u_by_theta[int(theta)] = u
        vp_by_theta[int(theta)] = vp
        vm_by_theta[int(theta)] = vm

    return PhaseModContext(
        thetas=thetas,
        U_by_theta=u_by_theta,
        Vp_by_theta=vp_by_theta,
        Vm_by_theta=vm_by_theta,
        base_mask=np.asarray(base_mask, dtype=bool),
        weights=weights,
    )


def estimate_phase_modulation_from_q(
    q_dy_dx: np.ndarray,
    ctx: PhaseModContext,
    min_overlap: int = 64,
) -> Dict[str, np.ndarray]:
    q = np.asarray(q_dy_dx, dtype=np.float64)
    if q.shape[0] != len(ctx.thetas) or q.shape[1] != 2:
        raise ValueError(f"Expected q shape ({len(ctx.thetas)},2), got {q.shape}.")

    phase_rad = np.full((len(ctx.thetas),), np.nan, dtype=np.float64)
    modulation = np.full((len(ctx.thetas),), np.nan, dtype=np.float64)
    rho_plus = np.full((len(ctx.thetas),), np.nan, dtype=np.float64)
    rho_minus = np.full((len(ctx.thetas),), np.nan, dtype=np.float64)
    n_plus = np.zeros((len(ctx.thetas),), dtype=np.int64)
    n_minus = np.zeros((len(ctx.thetas),), dtype=np.int64)

    for i, theta in enumerate(ctx.thetas):
        qy = float(q[i, 0])
        qx = float(q[i, 1])

        u = ctx.U_by_theta[int(theta)]
        vp0 = ctx.Vp_by_theta[int(theta)]
        vm0 = ctx.Vm_by_theta[int(theta)]

        vps = fourier_shift_spectrum(vp0, (qy, qx))
        vms = fourier_shift_spectrum(vm0, (-qy, -qx))

        valid_p = ctx.base_mask & (np.abs(vps) > 0.0) & (np.abs(u) > 0.0)
        valid_m = ctx.base_mask & (np.abs(vms) > 0.0) & (np.abs(u) > 0.0)

        n_p = int(np.count_nonzero(valid_p))
        n_m = int(np.count_nonzero(valid_m))
        n_plus[i] = n_p
        n_minus[i] = n_m
        if n_p < int(min_overlap) or n_m < int(min_overlap):
            continue

        alpha_p, rho_p = _vp_project(u[valid_p], vps[valid_p], ctx.weights[valid_p])
        alpha_m, rho_m = _vp_project(u[valid_m], vms[valid_m], ctx.weights[valid_m])
        ph = 0.5 * wrap_to_pi(np.angle(alpha_p) - np.angle(alpha_m))

        phase_rad[i] = float(ph)
        modulation[i] = float(abs(alpha_p) + abs(alpha_m))
        rho_plus[i] = float(rho_p)
        rho_minus[i] = float(rho_m)

    return {
        "phase_rad": phase_rad,
        "modulation": modulation,
        "rho_plus": rho_plus,
        "rho_minus": rho_minus,
        "n_plus": n_plus.astype(np.float64),
        "n_minus": n_minus.astype(np.float64),
    }
