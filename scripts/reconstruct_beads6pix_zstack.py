"""PCVP + CORA reconstruction of the beads_6pix z-stack.

Input
-----
``data/beads_6pix_5um_500nmstep_3angle3phase_256_wo_qwp_fireany.tif``
A (99, 256, 256) uint16 stack = 11 z-planes x 9 SIM frames. Frame layout is
z-major; within each z the 9 frames are angle-major (a0p0 a0p1 a0p2 a1p0 ...),
verified by clean 3-direction PCVP (dir1/dir2 confidence ~1.0 on every z).

Optics (user-supplied; dx corrected 0.135 nm -> 135 nm after confirmation):
    dx = 135 nm, lambda_em = 525 nm, NA = 0.8, 3 angles x 3 phases.

Pipeline (per z)
----------------
  1. Slice 9 frames, subtract per-z 1% camera floor.
  2. PCVP parameter estimation -> q_dy_dx (3,2) px + per-dir phase phi + conf.
  3. CORA complex-ratio Wiener fusion -> 2N x 2N SR image (PCVP phi as the
     per-direction phase offset; Gaussian apodisation of the SR spectrum).

Robustness
----------
q and the absolute illumination phase are physically z-invariant (a fixed
grating, only the focus changes). dir1/dir2 are rock-solid on every z; dir0
fails on the two most-defocused planes (z=2, z=3: confidence 0.14 / 0.09,
z=3 locks to an angular spurious peak). Per the user's decision we run PCVP
on *every* z (recorded in qc_per_z.json) but, for any (z, direction) whose
confidence is below ``CONF_MIN`` or whose q deviates from the cross-z
consensus by more than ``Q_TOL_PX``, we substitute the confidence-weighted
consensus q and phase for the reconstruction. Substitutions are flagged in
the QC JSON.

Outputs (result/<timestamp>_beads6pix_pcvp_cora/)
-------------------------------------------------
  SR_stack.tif                 float32 (11, 2N, 2N)  CORA SR per z
  widefield_2x_stack.tif       float32 (11, 2N, 2N)  mean-of-9 raw, 2x freq
                                                     zero-pad upsampled per z
  widefield_native_stack.tif   float32 (11, N, N)    mean-of-9 raw per z (ref)
  qc_per_z.json                full per-z PCVP params + consensus + flags
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "dist" / "pcvp"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from pcvp import (  # noqa: E402
    build_pupil,
    demodulate_3dirs_3phases,
    estimate_pcvp,
    otf_from_pupil,
)
from vpsim.cora_recon import cora_reconstruct  # noqa: E402
from vpsim.fft_utils import ifft2c  # noqa: E402

# Reuse the validated helpers from the single-folder pipeline.
from reconstruct_beads_pcvp import (  # noqa: E402
    _gauss_apodisation,
    pcvp_phase_modulation_per_dir,
    upsample_freq_zero_pad,
)

# ---- fixed inputs ----------------------------------------------------------
DATA = PROJECT_ROOT / "data" / "beads_6pix_5um_500nmstep_3angle3phase_256_wo_qwp_fireany.tif"
N = 256
DX = 135e-9          # 135 nm/pixel (user-confirmed correction of "0.135 nm")
LAM = 525e-9         # emission wavelength
NA = 0.8
N_ANGLES = 3
N_PHASES = 3
FRAMES_PER_Z = N_ANGLES * N_PHASES

# PCVP search prior (from the empirical diagnostic: |q| ~ 76.3 px, eta ~ 0.73)
Q_EXPECTED_PX = 76.3
Q_BAND_PX = 20.0
SEED_Q = np.array([[0.0, -76.1], [-68.2, 36.2], [67.4, 36.9]])  # (qy, qx) per dir

# Consensus / outlier-rejection thresholds
CONF_MIN = 0.30      # below this -> substitute consensus
Q_TOL_PX = 10.0      # |q - consensus| above this -> substitute consensus

# CORA knobs (same defaults validated on Beads_Data)
MU_REL = 1e-3
SUPPORT_THRESH_REL = 1e-4
APO_FWHM_FRAC = 1.3


def build_meta() -> dict:
    return dict(
        H=N, W=N, dx=DX, NA_det=NA, NA_illum=NA,
        lambda_em=LAM, lambda_ex=LAM, eta=Q_EXPECTED_PX / (2 * NA / LAM * DX * N),
        n_angles=N_ANGLES, n_phases=N_PHASES,
    )


def estimate_one_z(stack9: np.ndarray, meta: dict, OTF: np.ndarray):
    """PCVP on a single z (9 frames, floor-subtracted). Returns q, phi, conf."""
    stack3 = stack9.reshape(N_ANGLES, N_PHASES, N, N)
    bands, _ = demodulate_3dirs_3phases(stack3, assume_in_spatial=True)
    q_dy_dx, qc = estimate_pcvp(
        bands, OTF, q0_per_dir=SEED_Q, top_k=3,
        annular_prior=True, q_expected_px=Q_EXPECTED_PX, q_band_px=Q_BAND_PX,
        wiener_rel=1e-2, min_overlap_frac=0.20, require_negative_hessian=True,
    )
    q_dy_dx = np.asarray(q_dy_dx, dtype=np.float64)
    phi, modul = pcvp_phase_modulation_per_dir(qc)
    conf = np.array([qc[d].confidence for d in range(N_ANGLES)], dtype=np.float64)
    return q_dy_dx, phi, modul, conf


def align_sign(q_zd: np.ndarray, phi_zd: np.ndarray, ref_q: np.ndarray):
    """Resolve the +-q branch ambiguity per direction against a reference.

    PCVP may report either +q or -q for a direction; the two are physically
    equivalent if the phase sign is flipped with the q sign (the +1 and -1
    sidebands swap, so arg(a+)-arg(a-) negates -> phi -> -phi). We flip each
    (z, dir) onto the half-plane of ``ref_q[dir]`` so cross-z statistics are
    meaningful. Returns aligned copies (originals untouched).
    """
    nz, nd, _ = q_zd.shape
    qa = q_zd.copy()
    pa = phi_zd.copy()
    for d in range(nd):
        for z in range(nz):
            if float(np.dot(qa[z, d], ref_q[d])) < 0.0:
                qa[z, d] *= -1.0
                pa[z, d] *= -1.0
    return qa, pa


def circ_mean(angles: np.ndarray) -> float:
    return float(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))


def cora_sr(stack9: np.ndarray, meta: dict, q_dy_dx: np.ndarray,
            phi: np.ndarray) -> np.ndarray:
    """CORA reconstruction + Gaussian apodisation -> (2N, 2N) SR image."""
    _, inter = cora_reconstruct(
        stack9, meta, q_dy_dx, pha_off_per_dir=phi.copy(),
        mu_rel=MU_REL, support_thresh_rel=SUPPORT_THRESH_REL,
        return_intermediates=True,
    )
    q_max = float(np.max(np.linalg.norm(q_dy_dx, axis=1)))
    det_cut = 2.0 * meta["NA_det"] / meta["lambda_em"] * meta["dx"] * meta["H"]
    apo = _gauss_apodisation((2 * N, 2 * N), q_max + det_cut, fwhm_frac=APO_FWHM_FRAC)
    sr = np.real(ifft2c(inter["S"] * apo))
    sr = np.where(sr < 0.0, 0.0, sr)
    m = float(sr.max())
    if m > 0:
        sr = 255.0 * sr / m
    return sr.astype(np.float32)


def main() -> None:
    out_dir = PROJECT_ROOT / "result" / "20260528-152538_beads6pix_pcvp_cora"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = tifffile.imread(str(DATA)).astype(np.float64)
    if raw.shape != (99, N, N):
        raise RuntimeError(f"unexpected shape {raw.shape}, expected (99,{N},{N})")
    nz = raw.shape[0] // FRAMES_PER_Z
    print(f"loaded {raw.shape} -> {nz} z-planes x {FRAMES_PER_Z} frames")

    meta = build_meta()
    print(f"meta eta={meta['eta']:.3f}  q_expected={Q_EXPECTED_PX} +/-{Q_BAND_PX} px")
    P, _, _, _ = build_pupil(N, N, DX, NA, LAM)
    OTF, _ = otf_from_pupil(P)

    # ---- Pass 1: per-z PCVP estimation ------------------------------------
    Q = np.zeros((nz, N_ANGLES, 2))
    PHI = np.zeros((nz, N_ANGLES))
    MOD = np.zeros((nz, N_ANGLES))
    CONF = np.zeros((nz, N_ANGLES))
    floors = np.zeros(nz)
    stacks = []
    for z in range(nz):
        blk = raw[z * FRAMES_PER_Z:(z + 1) * FRAMES_PER_Z]
        floor = float(np.percentile(blk, 1.0))
        s9 = np.maximum(blk - floor, 0.0)
        stacks.append(s9)
        floors[z] = floor
        q, phi, mod, conf = estimate_one_z(s9, meta, OTF)
        Q[z], PHI[z], MOD[z], CONF[z] = q, phi, mod, conf
        print(f"  z={z:2d} floor={floor:5.0f} | " + " ".join(
            f"d{d}:|q|={np.hypot(*q[d]):5.1f} c={conf[d]:.2f}" for d in range(N_ANGLES)))

    # ---- Consensus (z-invariant q + phase) --------------------------------
    # Reference sign per direction = the highest-confidence z for that dir.
    ref_q = np.array([Q[int(np.argmax(CONF[:, d])), d] for d in range(N_ANGLES)])
    Qa, PHIa = align_sign(Q, PHI, ref_q)
    cons_q = np.zeros((N_ANGLES, 2))
    cons_phi = np.zeros(N_ANGLES)
    for d in range(N_ANGLES):
        good = CONF[:, d] >= CONF_MIN
        if not good.any():
            good = np.ones(nz, dtype=bool)
        cons_q[d] = np.median(Qa[good, d], axis=0)
        cons_phi[d] = circ_mean(PHIa[good, d])
    print("\nconsensus q (aligned, qy,qx) / phi(rad):")
    for d in range(N_ANGLES):
        print(f"  d{d}: ({cons_q[d,0]:+7.2f},{cons_q[d,1]:+7.2f}) |q|={np.hypot(*cons_q[d]):.2f}  phi={cons_phi[d]:+.4f}")

    # ---- Pass 2: per-z reconstruction with outlier substitution -----------
    sr_stack = np.zeros((nz, 2 * N, 2 * N), dtype=np.float32)
    wf_native = np.zeros((nz, N, N), dtype=np.float32)
    wf_2x = np.zeros((nz, 2 * N, 2 * N), dtype=np.float32)
    per_z_log = []
    for z in range(nz):
        q_use = Qa[z].copy()
        phi_use = PHIa[z].copy()
        subs = []
        for d in range(N_ANGLES):
            dist = float(np.hypot(*(Qa[z, d] - cons_q[d])))
            if CONF[z, d] < CONF_MIN or dist > Q_TOL_PX:
                q_use[d] = cons_q[d]
                phi_use[d] = cons_phi[d]
                subs.append(d)
        sr_stack[z] = cora_sr(stacks[z], meta, q_use, phi_use)

        wf = raw[z * FRAMES_PER_Z:(z + 1) * FRAMES_PER_Z].mean(axis=0)
        wf_native[z] = wf.astype(np.float32)
        wf_2x[z] = upsample_freq_zero_pad(wf, scale=2).astype(np.float32)

        tag = f"  [SUBSTITUTED dir {subs} -> consensus]" if subs else ""
        print(f"  recon z={z:2d} SR[min={sr_stack[z].min():.0f} max={sr_stack[z].max():.0f}]{tag}")
        per_z_log.append({
            "z": z,
            "floor_1pct": floors[z],
            "q_dy_dx_raw": Q[z].tolist(),
            "q_dy_dx_aligned": Qa[z].tolist(),
            "phi_aligned_rad": PHIa[z].tolist(),
            "modulation": MOD[z].tolist(),
            "confidence": CONF[z].tolist(),
            "q_used": q_use.tolist(),
            "phi_used_rad": phi_use.tolist(),
            "substituted_dirs": subs,
        })

    # ---- write stacks -----------------------------------------------------
    tifffile.imwrite(str(out_dir / "SR_stack.tif"), sr_stack)
    tifffile.imwrite(str(out_dir / "widefield_2x_stack.tif"), wf_2x)
    tifffile.imwrite(str(out_dir / "widefield_native_stack.tif"), wf_native)

    qc = {
        "data_file": DATA.name,
        "n_z": nz,
        "frames_per_z": FRAMES_PER_Z,
        "frame_layout": "z-major; within z angle-major (3 angles x 3 phases)",
        "optics": {"dx_m": DX, "lambda_em_m": LAM, "NA": NA,
                   "dx_note": "user wrote 0.135 nm; corrected to 135 nm (confirmed)"},
        "pcvp": {"q_expected_px": Q_EXPECTED_PX, "q_band_px": Q_BAND_PX,
                 "seed_q": SEED_Q.tolist(), "eta_implied": meta["eta"]},
        "cora": {"mu_rel": MU_REL, "support_thresh_rel": SUPPORT_THRESH_REL,
                 "apo_fwhm_frac": APO_FWHM_FRAC},
        "consensus": {"conf_min": CONF_MIN, "q_tol_px": Q_TOL_PX,
                      "q_dy_dx": cons_q.tolist(), "phi_rad": cons_phi.tolist()},
        "outputs": {
            "SR_stack.tif": list(sr_stack.shape),
            "widefield_2x_stack.tif": list(wf_2x.shape),
            "widefield_native_stack.tif": list(wf_native.shape),
        },
        "per_z": per_z_log,
    }
    with open(out_dir / "qc_per_z.json", "w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2)

    n_sub = sum(len(r["substituted_dirs"]) for r in per_z_log)
    print(f"\nDONE -> {out_dir}")
    print(f"  SR_stack.tif            {sr_stack.shape}")
    print(f"  widefield_2x_stack.tif  {wf_2x.shape}")
    print(f"  total dir-substitutions: {n_sub}")


if __name__ == "__main__":
    main()
