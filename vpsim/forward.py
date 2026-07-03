
from __future__ import annotations
import numpy as np
from typing import Dict, Tuple
from .types_cfg import SimParams
from .phantoms import phantom_star, phantom_microtubules
# from .fft_utils import fft2c, ifft2c, make_space_grid, make_freq_grid, build_pupil, otf_from_pupil, incoherent_cutoff, coherent_cutoff, nyquist_check
from .fft_utils import (
    fft2c, ifft2c, make_space_grid, make_freq_grid,
    build_pupil, otf_from_pupil, incoherent_cutoff, coherent_cutoff, nyquist_check
)

def _rand_object(params: SimParams, rng: np.random.Generator) -> np.ndarray:
    H, W = params.H, params.W
    obj = np.zeros((H, W), dtype=np.float32)
    # Seed sparse points then blur
    nnz = max(1, int(params.obj_density * H * W))
    ys = rng.integers(0, H, size=nnz)
    xs = rng.integers(0, W, size=nnz)
    obj[ys, xs] = 1.0
    # normalize to peak 1
    m = obj.max()
    if m > 0: obj /= m
    return obj.astype(np.float32)

def _illum_k(params: SimParams) -> float:
    fc_incoh = incoherent_cutoff(params.NA_det, params.lambda_em)
    if params.eta is not None:
        k = float(params.eta) * fc_incoh
    else:
        # two-beam interference frequency ~ 2*NA_illum/lambda_ex
        k = 2.0 * params.NA_illum / params.lambda_ex
    # clip to <= fc_incoh to stay within theoretical SIM shift range
    return float(min(k, fc_incoh))

def _angles_phases(params: SimParams, rng: np.random.Generator):
    # default equiangular 3 orientations and 3 phases
    thetas = np.linspace(0, 2*np.pi, params.n_angles, endpoint=False)
    phis0 = np.linspace(0, 2*np.pi, params.n_phases, endpoint=False)
    if params.phase_jitter_std > 0:
        phis = np.stack([phis0 + rng.normal(0.0, params.phase_jitter_std, size=params.n_phases)
                          for _ in range(params.n_angles)], axis=0)  # (n_angles, n_phases)
    else:
        phis = np.tile(phis0[None,:], (params.n_angles,1))
    return thetas, phis


def _phase_offsets_from_phases(phis: np.ndarray) -> np.ndarray:
    phis = np.asarray(phis, dtype=np.float64)
    n_phases = int(phis.shape[1])
    ideal = np.linspace(0.0, 2.0 * np.pi, n_phases, endpoint=False, dtype=np.float64)[None, :]
    dphi = phis - ideal
    z = np.mean(np.exp(1j * dphi), axis=1)
    return np.angle(z).astype(np.float64)

def simulate_stack(params: SimParams, obj: np.ndarray | None = None) -> Tuple[np.ndarray, Dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(params.obj_seed)

    # Object
    if obj is None:
        # obj = _rand_object(params, rng)
        if params.phantom.lower() == "star":
            r_out = params.star_radius
            obj = phantom_star(params.H, params.W, params.dx,
                            n_spokes=params.star_spokes,
                            r_outer=r_out,
                            r_inner=params.star_inner_radius,
                            soft_edge_px=params.star_soft_edge)
        elif params.phantom.lower() == "microtubules":
            obj = phantom_microtubules(
                                        params.H, params.W, params.dx,
                                        n_filaments=params.mt_count,
                                        length_um=params.mt_length_um,
                                        length_jitter_um=params.mt_length_jitter_um,
                                        width_nm=params.mt_width_nm,
                                        persistence_rad=params.mt_persistence_rad,
                                        step_px=params.mt_step_px,
                                        seed=params.obj_seed
                                        )
        else:
            obj = _rand_object(params, rng)  # 
    else:
        obj = np.asarray(obj, dtype=np.float32, order="C")
        if obj.shape != (params.H, params.W):
            raise ValueError(f"Provided obj shape {obj.shape} does not match (H,W)=({params.H},{params.W}).")

    # Illumination frequency and grids
    k = _illum_k(params)
    thetas, phis = _angles_phases(params, rng)
    phase_offsets = _phase_offsets_from_phases(phis)
    H, W, dx = params.H, params.W, params.dx
    X, Y = make_space_grid(H, W, dx)

    # Pupil/OTF from detection optics (with aberrations)
    P, fc_coh = None, None  # 
    P, fc_coh, phase_map, pupil_mask = build_pupil(
        H, W, dx, params.NA_det, params.lambda_em, params.zernike_coeffs
    )
    OTF, PSF = otf_from_pupil(P)
    fc_incoh = 2.0 * fc_coh
    ok, fN = nyquist_check(dx, fc_incoh)

    # WFE RMS
    phi_in = phase_map[pupil_mask]
    piston = phi_in.mean()
    rms_rad = float(np.sqrt(np.mean((phi_in - piston)**2)))
    rms_waves = float(rms_rad / (2*np.pi))
    rms_nm = float(rms_waves * params.lambda_em * 1e9)

    stack = np.zeros((params.n_angles*params.n_phases, H, W), dtype=np.float32)
    meta = {
        "H": H, "W": W, "dx": dx,
        "lambda_ex": params.lambda_ex, "NA_illum": params.NA_illum,
        "lambda_em": params.lambda_em, "NA_det": params.NA_det,
        "eta": params.eta, "k_illum_cpm": k, "contrast": params.contrast,
        "phase_jitter_std": params.phase_jitter_std,
        "thetas_rad": np.asarray(thetas, dtype=np.float64).tolist(),
        "phases_rad": np.asarray(phis, dtype=np.float64).tolist(),
        "phase0_per_dir_rad": np.asarray(phis[:, 0], dtype=np.float64).tolist(),
        "phase_offset_per_dir_rad": np.asarray(phase_offsets, dtype=np.float64).tolist(),
        "fc_coh": fc_coh, "fc_incoh": fc_incoh, "nyquist_ok": bool(ok), "fN": fN,
        "zernike_coeffs": dict(params.zernike_coeffs),
        "notes": "OTF derived from Zernike-augmented pupil; PSF normalized to sum=1; OTF(0)=1.",
        "wfe_rms_rad": rms_rad,
        "wfe_rms_waves": rms_waves,
        "wfe_rms_nm": rms_nm
    }

    idx = 0
    for ai, th in enumerate(thetas):
        kx, ky = k*np.cos(th), k*np.sin(th)
        phase_list = phis[ai]
        for pj, phi in enumerate(phase_list):
            illum = 1.0 + params.contrast * np.cos(2*np.pi*(kx*X + ky*Y) + phi)
            field = obj * illum
            img = np.real(ifft2c(fft2c(field) * OTF))
            # scale photons, add background
            img = params.Iph * img + params.background
            # non-neg and Poisson if requested
            img = np.clip(img, 0.0, None)
            if params.add_poisson:
                # Bug fix (VP-SIM v4): use the seeded Generator `rng` instead of the global
                # numpy RNG so that repeat experiments are fully reproducible.
                img = rng.poisson(img).astype(np.float32)
            stack[idx] = img.astype(np.float32)
            idx += 1

    return stack, meta, P, PSF, OTF, phase_map, pupil_mask, obj
