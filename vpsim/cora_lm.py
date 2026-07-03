"""LM aberration fitter, grid initialisation, multistart wrapper, and frequency
fusion for CORA-SIM.

Carved out of the legacy ``recon.py`` so the heavy reconstruction code lives
in its own module. Function bodies are unchanged from the original
``recon.py`` — this is a pure move.
"""
from __future__ import annotations
from typing import Dict, Tuple, Sequence, Optional, List, Any
import math
import numpy as np

from .fft_utils import build_pupil, otf_from_pupil, ifft2c
from .recon import Pair, fourier_shift_spectrum, wrap_to_pi


def build_lm_dataset(
    dphi_obs: Dict[Pair,np.ndarray],
    Wdict: Dict[Pair,np.ndarray],
    M: Dict[Pair,np.ndarray],
    Y: Dict[Tuple[int,int], np.ndarray],
    stride: int = 4,
    max_points: int = 80000,
    alpha_amp: float = 0.1,
    amp_eps: float = 1e-6,
    keep_w_frac: Optional[float] = None,
) -> Dict[str,Any]:
    """
    Convert phase-difference maps into a sparse weighted sample set for LM.

    This builds the sampled observations used by the Levenberg–Marquardt fit:

      - Phase channel:   E_obs = exp(i ΔΦ_obs)
      - Amplitude channel (optional): A_obs = log|Ya| − log|Yb|

    Following Eq. (33) in the manuscript, we subtract the *weighted mean* of A_obs
    **only for non-cross pairs** (e.g. (±1,0)), because those pairs contain unknown
    SIM demodulation scale factors Γ. For the (+1,−1) cross-pair we keep the mean
    (the ideal model has |Γ+|≈|Γ−|, so the constant offset is ~0).

    Optional keep_w_frac keeps only the top fraction of weights per pair (helps under strong noise).
    """
    rng = np.random.RandomState(0)
    pairs = list(dphi_obs.keys())
    ys_list: List[np.ndarray] = []
    xs_list: List[np.ndarray] = []
    sqrtw_list: List[np.ndarray] = []
    Eobs_list: List[np.ndarray] = []
    phase_obs_list: List[np.ndarray] = []
    amp_obs_list: List[np.ndarray] = []
    amp_sqrtw_list: List[np.ndarray] = []
    shape = next(iter(dphi_obs.values())).shape
    sel_total = 0

    for l in pairs:
        mask = M[l] & (Wdict[l] > 0)

        # Optional: keep only top fraction of weights in this pair
        if keep_w_frac is not None and np.any(mask):
            w_vals = Wdict[l][mask].astype(np.float64, copy=False)
            if w_vals.size > 0:
                thr = float(np.percentile(w_vals, 100.0 * (1.0 - float(keep_w_frac))))
                mask = mask & (Wdict[l] >= thr)

        # Regular subsampling on a grid
        if int(stride) > 1:
            submask = np.zeros_like(mask, dtype=bool)
            submask[::stride, ::stride] = True
            mask = mask & submask

        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            empty_i64 = np.empty((0,), dtype=np.int64)
            ys_list.append(empty_i64)
            xs_list.append(empty_i64)
            sqrtw_list.append(np.empty((0,), dtype=np.float64))
            Eobs_list.append(np.empty((0,), dtype=np.complex128))
            phase_obs_list.append(np.empty((0,), dtype=np.float64))
            amp_obs_list.append(np.empty((0,), dtype=np.float64))
            amp_sqrtw_list.append(np.empty((0,), dtype=np.float64))
            continue

        w = Wdict[l][ys, xs].astype(np.float64, copy=False)
        dphi = dphi_obs[l][ys, xs]
        Ya = Y[l[0]][ys, xs]
        Yb = Y[l[1]][ys, xs]

        amp_obs = np.log(np.abs(Ya) + float(amp_eps)) - np.log(np.abs(Yb) + float(amp_eps))
        is_cross_pair = (int(l[0][1]) * int(l[1][1]) < 0)
        w_sum = float(np.sum(w))
        if (not is_cross_pair) and w_sum > 0:
            amp_obs = amp_obs - float(np.sum(w * amp_obs) / w_sum)

        ys_list.append(ys)
        xs_list.append(xs)
        sqrtw_list.append(np.sqrt(w))
        Eobs_list.append(np.exp(1j * dphi))
        phase_obs_list.append(dphi.astype(np.float64, copy=False))
        amp_obs_list.append(amp_obs.astype(np.float64, copy=False))
        amp_sqrtw_list.append(np.sqrt(w * float(alpha_amp)))
        sel_total += int(ys.size)

    # Global cap on total samples (uniform random across all pairs)
    if sel_total > int(max_points) and sel_total > 0:
        keep = int(max_points)
        flat_offsets = np.cumsum([0] + [len(ys) for ys in ys_list])
        indices = np.arange(sel_total)
        chosen = set(int(i) for i in rng.choice(indices, size=keep, replace=False))

        new_ys, new_xs, new_sw, new_Eo = [], [], [], []
        new_phase, new_amp_sw, new_amp_obs = [], [], []
        for k, ys in enumerate(ys_list):
            if ys.size == 0:
                new_ys.append(ys)
                new_xs.append(xs_list[k])
                new_sw.append(sqrtw_list[k])
                new_Eo.append(Eobs_list[k])
                new_phase.append(phase_obs_list[k])
                new_amp_sw.append(amp_sqrtw_list[k])
                new_amp_obs.append(amp_obs_list[k])
                continue

            start_idx = int(flat_offsets[k])
            end_idx = int(flat_offsets[k + 1])
            picks = [i - start_idx for i in chosen if start_idx <= i < end_idx]

            if not picks:
                empty_i64 = np.empty((0,), dtype=np.int64)
                new_ys.append(empty_i64)
                new_xs.append(empty_i64)
                new_sw.append(np.empty((0,), dtype=np.float64))
                new_Eo.append(np.empty((0,), dtype=np.complex128))
                new_phase.append(np.empty((0,), dtype=np.float64))
                new_amp_sw.append(np.empty((0,), dtype=np.float64))
                new_amp_obs.append(np.empty((0,), dtype=np.float64))
            else:
                picks = np.array(picks, dtype=np.int64)
                new_ys.append(ys[picks])
                new_xs.append(xs_list[k][picks])
                new_sw.append(sqrtw_list[k][picks])
                new_Eo.append(Eobs_list[k][picks])
                new_phase.append(phase_obs_list[k][picks])
                new_amp_sw.append(amp_sqrtw_list[k][picks])
                new_amp_obs.append(amp_obs_list[k][picks])

        ys_list, xs_list, sqrtw_list, Eobs_list = new_ys, new_xs, new_sw, new_Eo
        phase_obs_list, amp_sqrtw_list, amp_obs_list = new_phase, new_amp_sw, new_amp_obs

    return {
        "pairs": pairs,
        "ys_list": ys_list,
        "xs_list": xs_list,
        "sqrtw_list": sqrtw_list,
        "Eobs_list": Eobs_list,
        "phase_obs_list": phase_obs_list,
        "amp_obs_list": amp_obs_list,
        "amp_sqrtw_list": amp_sqrtw_list,
        "shape": shape,
        "alpha_amp": float(alpha_amp),
        "amp_eps": float(amp_eps),
    }


def _gather_sw_Eobs(dataset: Dict[str,Any]) -> Tuple[np.ndarray, np.ndarray]:
    sw, Eo = [], []
    for s,e in zip(dataset["sqrtw_list"], dataset["Eobs_list"]):
        if s.size == 0: continue
        sw.append(s.ravel()); Eo.append(e.ravel())
    if not sw: return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.complex128)
    return np.concatenate(sw, axis=0), np.concatenate(Eo, axis=0)



def _gather_amp_obs(dataset: Dict[str,Any]) -> Tuple[np.ndarray, np.ndarray]:
    amp_sw, amp_obs = [], []
    for sw, obs in zip(dataset.get("amp_sqrtw_list", []), dataset.get("amp_obs_list", [])):
        if sw.size == 0:
            continue
        amp_sw.append(sw.ravel())
        amp_obs.append(obs.ravel())
    if not amp_sw:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
    return np.concatenate(amp_sw, axis=0), np.concatenate(amp_obs, axis=0)


def _gather_amp_for_dataset(amp_maps: Dict[Pair,np.ndarray], dataset: Dict[str,Any]) -> np.ndarray:
    vecs = []
    for l, ys, xs in zip(dataset["pairs"], dataset["ys_list"], dataset["xs_list"]):
        if ys.size == 0:
            continue
        vecs.append(amp_maps[l][ys, xs].ravel())
    if not vecs:
        return np.empty((0,), dtype=np.float64)
    return np.concatenate(vecs, axis=0)

def _gather_E_for_dataset(E_maps: Dict[Pair,np.ndarray], dataset: Dict[str,Any]) -> np.ndarray:
    vecs = []
    for l, ys, xs in zip(dataset["pairs"], dataset["ys_list"], dataset["xs_list"]):
        if ys.size == 0: continue
        vecs.append(E_maps[l][ys, xs].ravel())
    if not vecs: return np.empty((0,), dtype=np.complex128)
    return np.concatenate(vecs, axis=0)

def _unit(z: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return z / (np.abs(z) + float(eps))

def compute_H_e_maps_fftutils(Hc: np.ndarray, q_pix_per_dir: np.ndarray) -> Dict[Tuple[int,int], np.ndarray]:
    Hmaps: Dict[Tuple[int,int], np.ndarray] = {}
    for theta in range(3):
        q_dy, q_dx = q_pix_per_dir[theta]
        Hmaps[(theta, 0)]  = Hc
        # Hmaps[(theta, +1)] = fourier_shift_spectrum(Hc, (q_dy, q_dx))
        # Hmaps[(theta, -1)] = fourier_shift_spectrum(Hc, ( -q_dy,  -q_dx))
        # Match Y_phase used for phase-difference: (+1) -> H(u + q), (−1) -> H(u − q)
        Hmaps[(theta, +1)] = fourier_shift_spectrum(Hc, ( +q_dy, +q_dx))
        Hmaps[(theta, -1)] = fourier_shift_spectrum(Hc, ( -q_dy, -q_dx))

    return Hmaps

def compute_E_mod_maps_from_H(H_e_maps: Dict[Tuple[int,int], np.ndarray], pairs: List[Pair], eps: float = 1e-12) -> Dict[Pair,np.ndarray]:
    E: Dict[Pair,np.ndarray] = {}
    for l in pairs:
        a,b = l; Ha = H_e_maps[a]; Hb = H_e_maps[b]
        E[l] = _unit(Ha, eps=eps) * np.conj(_unit(Hb, eps=eps))
    return E


def lm_fit_aberrations_fftutils(
    dataset: Dict[str,Any],
    q_pix_per_dir: np.ndarray,
    modes_noll: List[int],
    dx_m: float,
    NA_det: float,
    lambda_em_m: float,
    c0_waves: Optional[np.ndarray] = None,
    max_iter: int = 8,
    fd_step_waves: float = 1e-3,
    lam0: float = 1e-2,
    verbose: bool = True,
    warm_start_clip_waves: float = 0.8,
    coeff_bound_waves: Optional[float] = 1.5,
    max_step_norm: Optional[float] = 0.35,
    do_warm_start: bool = True,
    warm_start_rho_min: float = 0.30,
    warm_start_rho_pair_min: float = 0.45,
) -> Tuple[np.ndarray, Dict[str,Any]]:
    """Levenberg–Marquardt fit for Zernike coefficients (waves RMS @ lambda_em).

Implements the *unit-circle weighted least squares* described in Sec. 4.8 of the manuscript:

  • Phase channel:     || sqrt(w) · (E_mod − E_obs) ||²
  • Amplitude channel: || sqrt(w_amp) · (A_mod − A_obs) ||²

Manuscript conventions
----------------------
* **Non-cross pairs** (e.g. ((θ,+1),(θ,0)) and ((θ,−1),(θ,0))): the SIM demodulation factors Γ
  introduce unknown pair-wise constants. We therefore:

  - re-phase the *model* per pair using Eq. (32), and
  - subtract the weighted mean of the log-amplitude term using Eq. (33).

* **Cross pairs** ((θ,+1),(θ,−1)): Δβ is fixed to 0 (Eq. (24)), so we keep the phase *absolute*
  and do **not** re-phase / re-center the model for those pairs.

Practical robustness features
-----------------------------
* Optional coefficient bounds and step-norm clipping for large aberrations.
* Optional warm-start via small-signal linearization, gated by a phase-coherence metric.
"""
    shape = dataset["shape"]
    H, W = int(shape[0]), int(shape[1])
    K = len(modes_noll)

    c = np.zeros((K,), dtype=np.float64) if c0_waves is None else np.asarray(c0_waves, dtype=np.float64).copy()

    sqrtw, Eobs = _gather_sw_Eobs(dataset)
    amp_sw, amp_obs = _gather_amp_obs(dataset)
    if sqrtw.size == 0 and amp_sw.size == 0:
        raise ValueError("No samples for LM.")

    pairs: List[Pair] = dataset["pairs"]
    lam = float(lam0)
    log: Dict[str, Any] = {
        "it": [],
        "loss": [],
        "lam": [],
        "step_norm": [],
        "final_loss": None,
        "warm_start_used": False,
    }
    amp_eps_fit = float(dataset.get("amp_eps", 1e-6))

    def _forward_from_coeffs(cvec: np.ndarray) -> Tuple[Dict[Pair,np.ndarray], Dict[Pair,np.ndarray]]:
        zdict = {int(j): float(v) for j, v in zip(modes_noll, cvec)}
        P, fc, phase_map, pupil_mask = build_pupil(H, W, dx_m, NA_det, lambda_em_m, zdict)
        Hc, _ = otf_from_pupil(P)
        H_e = compute_H_e_maps_fftutils(Hc, q_pix_per_dir)

        E_maps = compute_E_mod_maps_from_H(H_e, pairs)
        amp_maps: Dict[Pair, np.ndarray] = {}
        for l in pairs:
            a, b = l
            Ha = H_e[a]
            Hb = H_e[b]
            amp_maps[l] = (
                np.log(np.abs(Ha) + float(amp_eps_fit))
                - np.log(np.abs(Hb) + float(amp_eps_fit))
            )

        # Remove per-pair nuisance constants in the *model* using the same sampled points.
        #
        # Manuscript convention:
        #   - Non-cross pairs (e.g. (+1,0), (-1,0)) contain unknown SIM demodulation factors Γ,
        #     so we remove an arbitrary constant phase and (optionally) a constant log-amplitude offset.
        #   - The (+1,-1) cross-pair is kept *absolute* (Δβ=0), so we do **not** re-phase or re-center it.
        for idx, l in enumerate(pairs):
            ys = dataset["ys_list"][idx]
            xs = dataset["xs_list"][idx]
            if ys.size == 0:
                continue

            a, b = l
            is_cross_pair = (int(a[1]) * int(b[1]) < 0)
            if is_cross_pair:
                continue

            sw = dataset["sqrtw_list"][idx]
            w = (sw * sw).astype(np.float64, copy=False)

            # Phase gauge removal: E -> E * exp(-i phi_mean)
            Em = E_maps[l][ys, xs]
            z = np.sum(w * Em)
            if np.abs(z) > 0:
                phi = float(np.angle(z))
                E_maps[l] = E_maps[l] * np.exp(-1j * phi)

            # Amplitude offset removal: amp -> amp - mean(amp)
            amp_vals = amp_maps[l][ys, xs]
            w_sum = float(np.sum(w))
            if w_sum > 0:
                amp_mean = float(np.sum(w * amp_vals) / w_sum)
                amp_maps[l] = amp_maps[l] - amp_mean

        return E_maps, amp_maps

    def _loss_from_forward(E_maps: Dict[Pair,np.ndarray], amp_maps: Dict[Pair,np.ndarray]) -> float:
        E_mod = _gather_E_for_dataset(E_maps, dataset)
        amp_mod = _gather_amp_for_dataset(amp_maps, dataset)

        r_complex = sqrtw * (E_mod - Eobs)
        if amp_sw.size:
            r_amp = amp_sw * (amp_mod - amp_obs)
            r = np.concatenate([r_complex.real, r_complex.imag, r_amp], axis=0)
        else:
            r = np.concatenate([r_complex.real, r_complex.imag], axis=0)
        return float(np.dot(r, r))

    # ---- Warm-start (small-signal linearization on β offsets) ----
    # IMPORTANT:
    #   This warm-start assumes the *mean* phase of each pair is informative.
    #   For axisymmetric aberrations (e.g. defocus / spherical) the incoherent
    #   OTF is (almost) purely real, so phase-differences are dominated by 0/π
    #   sign flips. In that regime the per-pair circular mean can have very low
    #   coherence (|∑ w e^{iφ}| / ∑ w ≪ 1) and the linearization becomes unstable.
    #   We therefore **gate** the warm-start by a coherence metric.
    if do_warm_start and np.allclose(c, 0.0):
        try:
            # --- Coherence gate on observed phases ---
            # Compute per-pair coherence ρ_l = |∑ w e^{iφ}| / ∑ w.
            # If the aggregate coherence is too low, skip warm-start entirely.
            rho_wsum = 0.0
            rho_acc = 0.0
            good_pairs: set[Pair] = set()
            for idx, l in enumerate(pairs):
                phi_obs = dataset["phase_obs_list"][idx]
                if phi_obs.size == 0:
                    continue
                sw = dataset["sqrtw_list"][idx]
                w = (sw * sw).astype(np.float64, copy=False)
                wsum = float(np.sum(w))
                if wsum <= 0:
                    continue
                z = np.sum(w * np.exp(1j * phi_obs))
                rho = float(np.abs(z) / (wsum + 1e-12))
                rho_acc += wsum * rho
                rho_wsum += wsum
                if rho >= float(warm_start_rho_pair_min):
                    good_pairs.add(l)

            rho_agg = float(rho_acc / (rho_wsum + 1e-12)) if rho_wsum > 0 else 0.0
            if rho_agg < float(warm_start_rho_min) or len(good_pairs) == 0:
                # Not enough coherent phase information.
                raise RuntimeError("warm-start gated off: low phase coherence")

            zero_vec = np.zeros_like(c)
            E_maps0, _ = _forward_from_coeffs(zero_vec)
            phase0 = {l: np.angle(E_maps0[l]) for l in pairs}

            beta0: Dict[Pair, float] = {}
            beta_obs_ds: Dict[Pair, float] = {}
            pair_weights: Dict[Pair, float] = {}

            for idx, l in enumerate(pairs):
                if l not in good_pairs:
                    continue
                ys = dataset["ys_list"][idx]
                xs = dataset["xs_list"][idx]
                if ys.size == 0:
                    continue
                sqrtw_pair = dataset["sqrtw_list"][idx]
                w = (sqrtw_pair * sqrtw_pair).astype(np.float64)

                phi_obs = dataset["phase_obs_list"][idx]
                z_obs = np.sum(w * np.exp(1j * phi_obs))
                beta_obs_ds[l] = float(np.angle(z_obs)) if np.abs(z_obs) > 0 else 0.0

                phi0_vals = phase0[l][ys, xs]
                z0 = np.sum(w * np.exp(1j * phi0_vals))
                beta0[l] = float(np.angle(z0)) if np.abs(z0) > 0 else 0.0

                pair_weights[l] = float(np.sum(w))

            beta_pert_list: List[Dict[Pair, float]] = []
            for j_idx in range(K):
                c_pert = np.zeros_like(c)
                c_pert[j_idx] = float(fd_step_waves)
                E_maps_p, _ = _forward_from_coeffs(c_pert)
                beta_pert: Dict[Pair, float] = {}
                for idx, l in enumerate(pairs):
                    if l not in good_pairs:
                        continue
                    ys = dataset["ys_list"][idx]
                    xs = dataset["xs_list"][idx]
                    if ys.size == 0:
                        continue
                    sqrtw_pair = dataset["sqrtw_list"][idx]
                    w = (sqrtw_pair * sqrtw_pair).astype(np.float64)
                    phase_p = np.angle(E_maps_p[l][ys, xs])
                    z_p = np.sum(w * np.exp(1j * phase_p))
                    beta_pert[l] = float(np.angle(z_p)) if np.abs(z_p) > 0 else 0.0
                beta_pert_list.append(beta_pert)

            rows = []
            b_vec = []
            for l in pairs:
                if l not in good_pairs:
                    continue
                if l not in beta_obs_ds or l not in beta0:
                    continue
                resid = wrap_to_pi(beta_obs_ds[l] - beta0[l])

                row_vals = []
                for beta_pert in beta_pert_list:
                    b_val = beta_pert.get(l, beta0.get(l, 0.0))
                    row_vals.append(wrap_to_pi(b_val - beta0.get(l, 0.0)) / float(fd_step_waves))

                weight = math.sqrt(max(pair_weights.get(l, 0.0), 1e-12))
                rows.append(weight * np.array(row_vals, dtype=np.float64))
                b_vec.append(weight * resid)

            if rows:
                A = np.vstack(rows)
                b_arr = np.array(b_vec, dtype=np.float64)

                # Robust warm-start: the pair-mean phase linear system can be ill-conditioned,
                # especially near the diffraction-limited case (gt≈0). An unregularized LS
                # solution may then explode and get clipped to the bounds, creating large
                # false-positive coefficients. We therefore:
                #   (1) Skip warm-start when the weighted mean-phase residual is already tiny.
                #   (2) Use a conservative rcond (truncated SVD) to suppress unstable directions.
                beta_rms = float(np.sqrt(np.mean(b_arr**2))) if b_arr.size else 0.0
                beta_rms_min = 0.05  # rad
                if beta_rms >= beta_rms_min:
                    sol, *_ = np.linalg.lstsq(A, b_arr, rcond=1e-2)

                    clip = float(warm_start_clip_waves)
                    c = np.clip(sol, -clip, clip)
                    log["warm_start_used"] = True
                else:
                    log["warm_start_used"] = False

        except Exception:
            # Warm-start is a convenience; if it fails, continue with c=0
            pass

    # ---- LM loop ----
    for it in range(int(max_iter)):
        E_maps, amp_maps = _forward_from_coeffs(c)
        loss = _loss_from_forward(E_maps, amp_maps)

        # Finite-difference Jacobian
        E_mod = _gather_E_for_dataset(E_maps, dataset)
        amp_mod = _gather_amp_for_dataset(amp_maps, dataset)

        r_complex = sqrtw * (E_mod - Eobs)
        if amp_sw.size:
            r_amp = amp_sw * (amp_mod - amp_obs)
            r = np.concatenate([r_complex.real, r_complex.imag, r_amp], axis=0)
        else:
            r = np.concatenate([r_complex.real, r_complex.imag], axis=0)

        J_cols = []
        for j in range(K):
            c_pert = c.copy()
            c_pert[j] += float(fd_step_waves)
            E_maps_p, amp_maps_p = _forward_from_coeffs(c_pert)

            E_mod_p = _gather_E_for_dataset(E_maps_p, dataset)
            amp_mod_p = _gather_amp_for_dataset(amp_maps_p, dataset)

            dE = (E_mod_p - E_mod) / float(fd_step_waves)
            parts = [(sqrtw * dE.real), (sqrtw * dE.imag)]
            if amp_sw.size:
                dAmp = (amp_mod_p - amp_mod) / float(fd_step_waves)
                parts.append(amp_sw * dAmp)
            J_cols.append(np.concatenate(parts, axis=0))

        J = np.stack(J_cols, axis=1) if J_cols else np.zeros((r.size, 0), dtype=np.float64)

        JTJ = J.T @ J
        rhs = - J.T @ r
        JTJ[np.diag_indices_from(JTJ)] += lam

        try:
            step = np.linalg.solve(JTJ, rhs)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(JTJ, rhs, rcond=None)

        # Optional step clipping for stability
        step_norm = float(np.linalg.norm(step))
        if max_step_norm is not None and step_norm > float(max_step_norm) and step_norm > 0:
            step = step * (float(max_step_norm) / step_norm)
            step_norm = float(np.linalg.norm(step))

        c_new = c + step

        # Optional coefficient bounds (prevents divergence in very noisy cases)
        if coeff_bound_waves is not None:
            bnd = float(coeff_bound_waves)
            c_new = np.clip(c_new, -bnd, bnd)

        E_maps_new, amp_maps_new = _forward_from_coeffs(c_new)
        loss_new = _loss_from_forward(E_maps_new, amp_maps_new)

        if verbose:
            print(f"[LM] it={it} loss={loss:.6e} -> {loss_new:.6e}  lam={lam:.2e}  |step|={step_norm:.3e}")

        if loss_new < loss:
            c = c_new
            lam = max(lam * 0.3, 1e-6)
            log["it"].append(int(it))
            log["loss"].append(float(loss_new))
            log["lam"].append(float(lam))
            log["step_norm"].append(float(step_norm))

            # stopping criteria
            if abs(loss - loss_new) / (loss + 1e-12) < 1e-3 or step_norm < 1e-4:
                break
        else:
            lam = min(lam * 10.0, 1e6)

    # final loss
    try:
        E_maps_f, amp_maps_f = _forward_from_coeffs(c)
        log["final_loss"] = float(_loss_from_forward(E_maps_f, amp_maps_f))
    except Exception:
        log["final_loss"] = None

    return c, log


def dataset_loss_fftutils(
    dataset: Dict[str, Any],
    q_pix_per_dir: np.ndarray,
    modes_noll: List[int],
    coeffs_waves: np.ndarray,
    dx_m: float,
    NA_det: float,
    lambda_em_m: float,
) -> float:
    """Compute the same SSE objective used by :func:`lm_fit_aberrations_fftutils`.

    This helper exists mainly for **coarse global search / initialization**
    (e.g. axisymmetric modes such as defocus/spherical) where the LM capture
    range can be limited by local minima.

    Notes
    -----
    * Uses the exact same per-pair nuisance removal as LM:
        - phase: remove mean phasor angle of E_mod over the sampled points
        - amp:   remove weighted mean of log-amplitude over the sampled points
    * The returned value is a plain sum-of-squares (lower is better).
    """
    shape = dataset["shape"]
    H, W = int(shape[0]), int(shape[1])
    amp_eps_fit = float(dataset.get("amp_eps", 1e-6))

    # Build OTF from Zernike coefficients
    zdict = {int(j): float(v) for j, v in zip(modes_noll, np.asarray(coeffs_waves, dtype=np.float64))}
    P, _fc, _phase_map, _pupil_mask = build_pupil(H, W, dx_m, NA_det, lambda_em_m, zdict)
    Hc, _ = otf_from_pupil(P)
    H_e = compute_H_e_maps_fftutils(Hc, q_pix_per_dir)

    pairs: List[Pair] = dataset["pairs"]

    sse = 0.0
    for idx, l in enumerate(pairs):
        ys = dataset["ys_list"][idx]
        xs = dataset["xs_list"][idx]
        if ys.size == 0:
            continue
        a, b = l
        Ha = H_e[a]
        Hb = H_e[b]

        # Model maps
        E_map = _unit(Ha) * np.conj(_unit(Hb))
        amp_map = (
            np.log(np.abs(Ha) + amp_eps_fit)
            - np.log(np.abs(Hb) + amp_eps_fit)
        )

        # Remove per-pair nuisance constants using the *same sampled points* as in dataset.
        # (Must match the behaviour in lm_fit_aberrations_fftutils.)
        sw = dataset["sqrtw_list"][idx]
        w = (sw * sw).astype(np.float64, copy=False)

        is_cross_pair = (int(a[1]) * int(b[1]) < 0)

        # Phase gauge removal for non-cross pairs only.
        if not is_cross_pair:
            Em = E_map[ys, xs]
            z = np.sum(w * Em)
            if np.abs(z) > 0:
                phi = float(np.angle(z))
                E_map = E_map * np.exp(-1j * phi)

        # Amplitude offset removal for non-cross pairs only.
        amp_vals = amp_map[ys, xs]
        if not is_cross_pair:
            w_sum = float(np.sum(w))
            if w_sum > 0:
                amp_mean = float(np.sum(w * amp_vals) / w_sum)
                amp_vals = amp_vals - amp_mean


        # Residuals
        E_mod = E_map[ys, xs]
        E_obs = dataset["Eobs_list"][idx]
        r = sw * (E_mod - E_obs)
        sse += float(np.dot(r.real, r.real) + np.dot(r.imag, r.imag))

        amp_sw = dataset["amp_sqrtw_list"][idx]
        if amp_sw.size:
            amp_obs = dataset["amp_obs_list"][idx]
            r_amp = amp_sw * (amp_vals - amp_obs)
            sse += float(np.dot(r_amp, r_amp))

    return float(sse)


def axisymmetric_grid_init_fftutils(
    dataset: Dict[str, Any],
    q_pix_per_dir: np.ndarray,
    modes_noll: List[int],
    dx_m: float,
    NA_det: float,
    lambda_em_m: float,
    axisym_modes: List[int] = [4, 11],
    bound_waves: float = 1.5,
    coarse_step: float = 0.10,
    refine_step: float = 0.02,
    fine_step: float = 0.005,
    passes: int = 2,
    verbose: bool = False,
) -> np.ndarray:
    """Coarse global search for axisymmetric Zernike modes.

    Why we need this
    ----------------
    For m=0 modes (defocus j=4, spherical j=11, ...), the incoherent OTF is
    almost purely real. The phase channel therefore provides limited gradient
    information and the LM objective can have many local minima (sign flips at
    OTF zeros). A short 1D grid search per mode is cheap and dramatically
    improves capture range.

    The search is done in a coordinate-descent style:
      - sweep one coefficient while keeping the others fixed
      - repeat for a few passes (usually 2 is enough)

    Returns
    -------
    coeffs_init_waves : ndarray, shape (len(modes_noll),)
        Initialization vector in the same order as modes_noll.
    """
    modes_noll = [int(m) for m in modes_noll]
    axisym_modes = [int(m) for m in axisym_modes if int(m) in modes_noll]
    K = len(modes_noll)

    # NOTE:
    # For axisymmetric modes under the OTF-ratio phase model, the sign is
    # inherently ambiguous (and can flip depending on OTF zero crossings).
    # This initializer therefore treats the search as unsigned; it primarily
    # aims to land near the correct *magnitude*.
    signed = False
    c = np.zeros((K,), dtype=np.float64)

    if not axisym_modes:
        return c

    def _grid_1d(center: float, step: float, half_span: float) -> np.ndarray:
        if signed:
            lo = max(-float(bound_waves), center - half_span)
        else:
            lo = max(0.0, center - half_span)
        hi = min(float(bound_waves), center + half_span)
        # ensure inclusive hi
        n = int(np.floor((hi - lo) / step + 0.5)) + 1
        return lo + step * np.arange(max(n, 1), dtype=np.float64)

    # Indices into c for each axisym mode
    idx_map = {m: modes_noll.index(m) for m in axisym_modes}

    # Coordinate-descent passes
    for _pass in range(int(passes)):
        for m in axisym_modes:
            mi = idx_map[m]

            # --- Coarse sweep ---
            best_v = float(c[mi]) if signed else float(abs(c[mi]))
            best_loss = float("inf")
            grid_pos = np.arange(0.0, float(bound_waves) + 1e-12, float(coarse_step))
            grid = np.concatenate((-grid_pos[:0:-1], grid_pos)) if signed else grid_pos
            for v in grid:
                c_try = c.copy()
                c_try[mi] = float(v)
                L = dataset_loss_fftutils(dataset, q_pix_per_dir, modes_noll, c_try, dx_m, NA_det, lambda_em_m)
                if L < best_loss:
                    best_loss = L
                    best_v = float(v)

            # --- Refine around best ---
            for step, span in [(float(refine_step), 0.20), (float(fine_step), 0.05)]:
                grid = _grid_1d(best_v, step, half_span=span)
                for v in grid:
                    c_try = c.copy()
                    c_try[mi] = float(v)
                    L = dataset_loss_fftutils(dataset, q_pix_per_dir, modes_noll, c_try, dx_m, NA_det, lambda_em_m)
                    if L < best_loss:
                        best_loss = L
                        best_v = float(v)

            c[mi] = float(best_v)
            if verbose:
                print(f"[axisym-init] pass={_pass} mode={m} -> {best_v:.4f} waves  (loss={best_loss:.3e})")

    return c




def single_mode_grid_init_fftutils(
    dataset: Dict[str, Any],
    q_pix_per_dir: np.ndarray,
    modes_noll: Sequence[int],
    dx_m: float,
    NA_det: float,
    lambda_em_m: float,
    mode_noll: int,
    signed: bool = False,
    bound_waves: float = 1.5,
    coarse_step: float = 0.10,
    refine_step: float = 0.02,
    fine_step: float = 0.005,
    verbose: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Coarse-to-fine **1D** grid initialization for a *single* Zernike mode (in waves).

    This is primarily intended for "real-OTF" modes in incoherent fluorescence (e.g. defocus/astig/spherical),
    where the incoherent OTF phase is (nearly) binary {0, π}. In that regime, the complex-ratio phase residual
    creates many sharp local minima (sign-flip basins) and LM (finite-difference Gauss-Newton) can fail unless
    the start point is already very close to the correct basin (often within ~0.01 waves).

    We therefore evaluate the full dataset loss on a 1D grid, then refine around the best point.

    Returns
    -------
    c_init : (K,) ndarray
        Initial coefficient vector in the same ordering as `modes_noll`, with only `mode_noll` nonzero.
    best_loss : float
        Dataset loss at `c_init`.
    """
    modes_noll = list(modes_noll)
    if mode_noll not in modes_noll:
        raise ValueError(f"mode_noll={mode_noll} is not in modes_noll={modes_noll}")

    mi = modes_noll.index(int(mode_noll))
    K = len(modes_noll)

    bound = float(bound_waves)
    if bound <= 0:
        c0 = np.zeros(K, dtype=float)
        return c0, float("inf")

    def _eval(v: float) -> float:
        c = np.zeros(K, dtype=float)
        c[mi] = float(v)
        return dataset_loss_fftutils(
            dataset=dataset,
            q_pix_per_dir=q_pix_per_dir,
            modes_noll=modes_noll,
            coeffs_waves=c,
            dx_m=dx_m,
            NA_det=NA_det,
            lambda_em_m=lambda_em_m,
        )

    best_v = 0.0
    best_L = float("inf")

    # --- Coarse scan ---
    step = float(coarse_step)
    if step <= 0:
        step = 0.10
    grid = np.arange((-bound if signed else 0.0), bound + 1e-12, step, dtype=float)
    for v in grid:
        L = _eval(v)
        if L < best_L:
            best_L = L
            best_v = float(v)

    # --- Refinements (fixed spans, robust in practice) ---
    for step, span in ((float(refine_step), 0.20), (float(fine_step), 0.05)):
        if step <= 0:
            continue
        if signed:
            lo = max(-bound, best_v - span)
            hi = min(bound, best_v + span)
        else:
            lo = max(0.0, best_v - span)
            hi = min(bound, best_v + span)
        grid = np.arange(lo, hi + 1e-12, step, dtype=float)
        for v in grid:
            L = _eval(v)
            if L < best_L:
                best_L = L
                best_v = float(v)

    c_init = np.zeros(K, dtype=float)
    c_init[mi] = float(best_v)

    if verbose:
        print(f"[single_mode_grid_init] j={mode_noll} -> {best_v:.4f} waves | loss={best_L:.3e}")

    return c_init, float(best_L)


def multistart_fit_aberrations_fftutils(
    dataset: Dict[str,Any],
    q_pix_per_dir: np.ndarray,
    modes_noll: List[int],
    dx_m: float,
    NA_det: float,
    lambda_em_m: float,
    n_starts: int = 8,
    init_rms_waves: float = 0.6,
    seed: int = 0,
    probe_iter: int = 20,
    refine_iter: int = 60,
    fd_step_waves: float = 2e-3,
    lam0: float = 1e-2,
    warm_start_clip_waves: float = 0.8,
    coeff_bound_waves: Optional[float] = 1.5,
    max_step_norm: Optional[float] = 0.35,
    verbose: bool = True,
    extra_inits: Optional[List[np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str,Any]]:
    """
    Multi-start wrapper to improve capture range for large aberrations (e.g. ~0.5 waves RMS).

    Strategy:
      1) Generate several initial coefficient vectors (including zero + random RMS-bounded).
      2) Run a short "probe" LM from each start, pick the best final_loss.
      3) Run a longer "refine" LM from the best probe solution.

    Returns best coefficients and a log containing probe summaries + refine log.
    """
    rng = np.random.default_rng(int(seed))
    K = len(modes_noll)

    inits: List[np.ndarray] = []
    inits.append(np.zeros((K,), dtype=np.float64))

    # Axis seeds: excite one mode at a time (helps when a single low-order mode dominates).
    # This is much more reliable than purely random 6D directions for the Z5–Z8 sweep use-case.
    if init_rms_waves and init_rms_waves > 0:
        amp = float(init_rms_waves)
        for kk in range(K):
            vpos = np.zeros((K,), dtype=np.float64)
            vpos[kk] = amp
            inits.append(vpos)
            inits.append(-vpos)

    # User-provided (or upstream) initializations, e.g. axisymmetric grid init.
    if extra_inits:
        for v in extra_inits:
            vv = np.asarray(v, dtype=np.float64).reshape((K,))
            inits.append(vv.copy())

    # Random starts with bounded RMS
    # RMS(c) = sqrt(mean(c^2)); => ||c||_2 = sqrt(K) * RMS
    max_norm = float(init_rms_waves) * math.sqrt(max(K, 1))
    for _ in range(max(int(n_starts) - 1, 0)):
        v = rng.normal(size=(K,))
        v_norm = float(np.linalg.norm(v))
        if v_norm > 0:
            v = v / v_norm
        r = float(rng.uniform(0.0, max_norm))
        inits.append((v * r).astype(np.float64))

    probe_logs = []
    best_c = None
    best_loss = float("inf")

    # Remove near-duplicates (helps avoid wasting time on identical starts)
    uniq: List[np.ndarray] = []
    for v in inits:
        if not any(np.allclose(v, u, atol=1e-9, rtol=0.0) for u in uniq):
            uniq.append(v)
    inits = uniq

    for si, c0 in enumerate(inits):
        try:
            c_est, log_est = lm_fit_aberrations_fftutils(
                dataset=dataset,
                q_pix_per_dir=q_pix_per_dir,
                modes_noll=modes_noll,
                dx_m=dx_m,
                NA_det=NA_det,
                lambda_em_m=lambda_em_m,
                c0_waves=c0,
                max_iter=int(probe_iter),
                fd_step_waves=float(fd_step_waves),
                lam0=float(lam0),
                verbose=(verbose and si == 0),
                warm_start_clip_waves=float(warm_start_clip_waves),
                coeff_bound_waves=coeff_bound_waves,
                max_step_norm=max_step_norm,
                do_warm_start=True,
            )
            loss = log_est.get("final_loss", None)
            loss_val = float(loss) if loss is not None else float("inf")
            norm2 = float(np.sum(np.asarray(c_est, dtype=np.float64) ** 2))
            probe_logs.append({
                "start_idx": si,
                "c0": c0.tolist(),
                "final_loss": loss_val,
                "norm2": norm2,
                "c_est": c_est.tolist(),
            })
        except Exception as e:
            probe_logs.append({"start_idx": si, "c0": c0.tolist(), "error": str(e)})

    # Select best probe result.
    # Prefer the smallest-norm solution among near-ties in loss to suppress
    # spurious large-coefficient minima (common around gt≈0 and in noisy cases).
    ok = [d for d in probe_logs if ("final_loss" in d and "c_est" in d)]
    if not ok:
        raise RuntimeError("All multistart attempts failed.")

    best_loss = min(d["final_loss"] for d in ok)
    tol_rel = 0.01  # 1% loss tolerance
    near = [d for d in ok if d["final_loss"] <= best_loss * (1.0 + tol_rel)]
    best = min(near, key=lambda d: d.get("norm2", float("inf")))
    best_c = np.asarray(best["c_est"], dtype=np.float64)

    # Refine from best probe
    c_ref, log_ref = lm_fit_aberrations_fftutils(
        dataset=dataset,
        q_pix_per_dir=q_pix_per_dir,
        modes_noll=modes_noll,
        dx_m=dx_m,
        NA_det=NA_det,
        lambda_em_m=lambda_em_m,
        c0_waves=best_c,
        max_iter=int(refine_iter),
        fd_step_waves=float(fd_step_waves),
        lam0=float(lam0),
        verbose=verbose,
        warm_start_clip_waves=float(warm_start_clip_waves),
        coeff_bound_waves=coeff_bound_waves,
        max_step_norm=max_step_norm,
        do_warm_start=False,
    )
    out_log: Dict[str, Any] = {
        "probe_logs": probe_logs,
        "best_probe_loss": float(best_loss),
        "refine_log": log_ref,
    }
    return c_ref, out_log


# ---------------------------
# Step 5: fusion reconstruction with calibrated OTF
# ---------------------------
def fuse_reconstruction(
    Y: Dict[Tuple[int,int], np.ndarray],
    q_pix_per_dir: np.ndarray,
    zernike_noll: List[int],
    coeffs_waves: np.ndarray,
    dx_m: float, NA_det: float, lambda_em_m: float,
    mu_rel: float = 1e-3
) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int,int], np.ndarray]]:
    """
    Frequency fusion:
      S = sum_e W_e * conj(H_e) * Y_e / (|H_e|^2 + mu),   mu = mu_rel * max(|H_e|^2)
      recon = ifft2c(S).real
    Simple per-band weights: W_e ~ |H_e|^2, normalized over bands at each pixel.
    """
    # Build calibrated OTF
    any_key = next(iter(Y)); H,W = Y[any_key].shape
    zdict = {int(j): float(v) for j, v in zip(zernike_noll, coeffs_waves)}
    P, fc, phase_map, pupil_mask = build_pupil(H, W, dx_m, NA_det, lambda_em_m, zdict)
    Hc, _ = otf_from_pupil(P)
    H_e = compute_H_e_maps_fftutils(Hc, q_pix_per_dir)
    # band weights
    He_pow = {e: np.abs(H_e[e])**2 for e in H_e.keys()}
    denom_norm = np.zeros((H,W), dtype=np.float64)
    for e in He_pow: denom_norm += He_pow[e]
    denom_norm = np.maximum(denom_norm, 1e-12)
    W_e = {e: He_pow[e] / denom_norm for e in He_pow}
    mu = float(mu_rel) * float(np.max(denom_norm))
    # fusion
    numer = np.zeros((H,W), dtype=np.complex128)
    denom = np.zeros((H,W), dtype=np.float64)
    for e in Y.keys():
        He = H_e[e]; We = W_e[e]; Ye = Y[e]
        denom += We * (np.abs(He)**2 + mu)
        numer += We * np.conj(He) * Ye
    S = numer / np.maximum(denom, 1e-12)
    recon = np.real(ifft2c(S))
    return recon, S, H_e
