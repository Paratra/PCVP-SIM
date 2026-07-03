"""Cross-power rescue pass for the data/20260604 PCVP+CORA reconstructions.

Each multi-power dataset (beads_1, beads_2, cell_1..4) is the SAME sample
imaged at 5 powers (100/75/50/25/10 mW). The illumination grating geometry q
is therefore *power-invariant* -- only SNR changes. We exploit this exactly as
scripts/reconstruct_beads6pix_zstack.py does across z: estimate q per power,
take a robust cross-power CONSENSUS q (component-wise median, which rejects the
minority of frames where PCVP failed), and for any (power, direction) whose own
estimate is untrustworthy substitute the consensus q + consensus phase before
CORA.

Two corrections relative to the first batch (scripts/reconstruct_20260604.py):
  1. beads_1 is re-run at eta=0.22 (its filename sp=0.22). Verified: at 0.22
     beads_1 gives a stable |q| ~ 49/43/47 px across all powers, whereas the
     uniform eta=0.30 prior pulled it onto inconsistent spurious peaks (55-69).
  2. Cross-power consensus substitution for failed/weak frames (e.g. cell_1 and
     cell_3 at 10 mW, and the beads_1 75 mW total failure).

Only the affected output folders are overwritten:
  - all 5 beads_1 powers (eta changed 0.30 -> 0.22), and
  - any eta=0.30 power that has >=1 substituted direction.
Datasets/powers that were already reliable are left untouched.
other_cells (independent single 100 mW cells) are not multi-power and are left
as delivered.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import reconstruct_beads_pcvp as R  # noqa: E402
from vpsim.cora_recon import cora_reconstruct  # noqa: E402
from vpsim.fft_utils import ifft2c  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "data" / "20260604"
OUT_ROOT = PROJECT_ROOT / "result" / "20260604"

# Per-dataset eta (resolution factor). beads_1 is sp=0.22; the rest sp=0.3.
ETA = {"beads_1": 0.22}
ETA_DEFAULT = 0.30

Q_BAND_PX = 20.0
MU_REL = 1e-3
SUPPORT_THRESH_REL = 1e-4
APO_FWHM_FRAC = 1.3

# Consensus / substitution thresholds.
CONF_MIN = 0.50       # below -> not trustworthy, substitute consensus
Q_TOL_PX = 6.0        # |q - consensus| above -> substitute consensus
MOD_FLOOR = 0.03      # exclude near-zero-modulation frames from phase averaging

MULTI = ["beads_1", "beads_2", "cell_1", "cell_2", "cell_3", "cell_4"]


# --------------------------------------------------------------------------- #
def circ_mean(angles: np.ndarray) -> float:
    a = np.asarray(angles, dtype=np.float64)
    if a.size == 0:
        return 0.0
    return float(np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a))))


def load_floor_subtracted(tif: Path):
    raw = tifffile.imread(str(tif)).astype(np.float64)
    floor = float(np.percentile(raw, 1.0))
    stack = np.maximum(raw - floor, 0.0)
    return raw, stack, floor


def estimate_power_pcvp(tif: Path, eta: float):
    """Fresh PCVP for one power. Returns q(3,2), phi(3), conf(3), mod(3)."""
    raw, stack, _ = load_floor_subtracted(tif)
    meta = R.build_meta({"NA": 1.5, "Lambda": 515.0, "dx": 72.2,
                         "illumination_factor": eta}, raw.shape[1], raw.shape[2])
    q, qc, _ = R.estimate_q_with_qc(stack, meta, q_band_px=Q_BAND_PX)
    phi, mod = R.pcvp_phase_modulation_per_dir(qc)
    conf = np.array([qc[d].confidence for d in range(3)], dtype=np.float64)
    return np.asarray(q, np.float64), np.asarray(phi, np.float64), conf, np.asarray(mod, np.float64)


def read_existing_estimate(stem: str, ds: str):
    """Read q/phi/conf/mod from the first-batch qc.json (eta=0.30 datasets)."""
    qcp = OUT_ROOT / ds / stem / "qc.json"
    d = json.load(open(qcp, encoding="utf-8"))
    q = np.asarray(d["q_dy_dx"], dtype=np.float64)
    pd = d["per_dir"]
    phi = np.array([pd[str(k)]["initial_phase_rad"] for k in range(3)], dtype=np.float64)
    conf = np.array([pd[str(k)]["confidence"] for k in range(3)], dtype=np.float64)
    mod = np.array([pd[str(k)]["modulation_depth"] for k in range(3)], dtype=np.float64)
    return q, phi, conf, mod


def align_sign(Q: np.ndarray, PHI: np.ndarray, ref_q: np.ndarray):
    """Flip the +-q branch (and phase sign) of each (power, dir) onto ref_q[dir]."""
    Qa, PHIa = Q.copy(), PHI.copy()
    P, D, _ = Q.shape
    for d in range(D):
        for p in range(P):
            if float(np.dot(Qa[p, d], ref_q[d])) < 0.0:
                Qa[p, d] *= -1.0
                PHIa[p, d] *= -1.0
    return Qa, PHIa


def reconstruct_and_save(tif: Path, ds: str, eta: float, q_use: np.ndarray,
                         phi_use: np.ndarray, subbed: list, rescue_meta: dict) -> dict:
    """CORA + apodisation + full reference-format output, overwriting the folder.

    Mirrors reconstruct_beads_pcvp.run_one's CORA branch + saving exactly, but
    takes an externally supplied (q_use, phi_use) instead of running PCVP.
    """
    stem = tif.stem
    out_dir = OUT_ROOT / ds / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    raw, stack, floor = load_floor_subtracted(tif)
    H, W = raw.shape[1], raw.shape[2]
    meta = R.build_meta({"NA": 1.5, "Lambda": 515.0, "dx": 72.2,
                         "illumination_factor": eta}, H, W)
    q_use = np.asarray(q_use, np.float64)
    phi_use = np.asarray(phi_use, np.float64)

    # --- CORA (identical to run_one) ---
    _, inter = cora_reconstruct(
        stack, meta, q_use, pha_off_per_dir=phi_use.copy(),
        mu_rel=MU_REL, support_thresh_rel=SUPPORT_THRESH_REL,
        return_intermediates=True,
    )
    q_max = float(np.max(np.linalg.norm(q_use, axis=1)))
    det_cutoff_px = 2.0 * meta["NA_det"] / meta["lambda_em"] * meta["dx"] * meta["H"]
    apo = R._gauss_apodisation((2 * H, 2 * H), q_max + det_cutoff_px, fwhm_frac=APO_FWHM_FRAC)
    S_apo = inter["S"] * apo
    sr_img = np.real(ifft2c(S_apo))
    sr_img = np.where(sr_img < 0.0, 0.0, sr_img)
    m_val = float(sr_img.max())
    if m_val > 0:
        sr_img = 255.0 * sr_img / m_val
    sr_img = np.ascontiguousarray(sr_img, dtype=np.float64)
    merged_otf = np.ascontiguousarray(inter["sup"], dtype=np.float64)
    sr_spec_mag = np.abs(S_apo).astype(np.float32)

    wf = raw.mean(axis=0)
    wf_2x = R.upsample_freq_zero_pad(wf, scale=2)

    R.write_tif(out_dir / "SR_image.tif", sr_img)
    R.write_tif(out_dir / "merged_SR_OTF.tif", merged_otf)
    R.write_tif(out_dir / "SR_spectrum_premIFFT_log_mag.tif",
                np.log1p(sr_spec_mag.astype(np.float32)))
    R.write_tif(out_dir / "widefield.tif", wf)
    R.write_tif(out_dir / "widefield_upsampled_2x.tif", wf_2x)
    R.save_pcvp_score_maps(stack, meta, q_use, out_dir, crop_px=200)

    radii = [float(np.hypot(*q_use[d])) for d in range(3)]
    qc_text = {
        "dataset": stem,
        "file": tif.name,
        "raw_floor_subtracted": floor,
        "raw_peak": float(raw.max()),
        "meta": {k: (float(v) if isinstance(v, float) else v) for k, v in meta.items()},
        "method": "cora",
        "mu_rel": MU_REL,
        "support_thresh_rel": SUPPORT_THRESH_REL,
        "apo_fwhm_frac": APO_FWHM_FRAC,
        "q_band_px": Q_BAND_PX,
        "cora_phase_offsets_rad": phi_use.tolist(),
        "q_dy_dx": q_use.tolist(),
        "q_radii_px": radii,
        "rescue": rescue_meta | {"substituted_dirs": subbed},
        "per_dir": {
            int(d): {
                "q_dy": float(q_use[d, 0]),
                "q_dx": float(q_use[d, 1]),
                "phase_used_rad": float(phi_use[d]),
                "substituted": bool(d in subbed),
            } for d in range(3)
        },
        "sr_image_stats": {"shape": list(sr_img.shape), "min": float(sr_img.min()),
                           "max": float(sr_img.max()), "mean": float(sr_img.mean())},
        "merged_otf_stats": {"max": float(merged_otf.max())},
    }
    with open(out_dir / "qc.json", "w", encoding="utf-8") as f:
        json.dump(qc_text, f, indent=2)
    return qc_text


def process_dataset(ds: str) -> list:
    eta = ETA.get(ds, ETA_DEFAULT)
    eta_changed = ds in ETA  # only beads_1 changed eta from the first batch
    tifs = sorted((DATA_ROOT / ds).glob("*.tif"))
    stems = [t.stem for t in tifs]
    print(f"\n=== {ds}  (eta={eta}, {len(tifs)} powers) ===")

    # ---- Pass 1: per-power estimates ----
    Q = np.zeros((len(tifs), 3, 2)); PHI = np.zeros((len(tifs), 3))
    CONF = np.zeros((len(tifs), 3)); MOD = np.zeros((len(tifs), 3))
    for p, tif in enumerate(tifs):
        if eta_changed:
            q, phi, conf, mod = estimate_power_pcvp(tif, eta)          # fresh PCVP @ 0.22
        else:
            q, phi, conf, mod = read_existing_estimate(stems[p], ds)   # reuse batch result
        Q[p], PHI[p], CONF[p], MOD[p] = q, phi, conf, mod
        print(f"  {tif.stem[-12:]:12s} " + " ".join(
            f"d{d}:|q|={np.hypot(*q[d]):4.0f} c={conf[d]:.2f} m={mod[d]:.2f}" for d in range(3)))

    # ---- Consensus (power-invariant geometry) ----
    # Anchor each direction on its single most reliable power (max conf, then
    # max modulation), align the +-q branch to it, then take the median of the
    # CLUSTER of powers that agree with that anchor within Q_TOL. A plain
    # component-wise median over all powers is NOT robust here: when a
    # direction's per-power vectors are bimodal in *angle* (not just +-sign, as
    # happens for the weak-modulation beads_1 dir1: ~26 deg vs ~72 deg) the
    # median lands between the two clusters and collapses the magnitude.
    best = np.argmax(CONF * 1000.0 + MOD, axis=0)       # most reliable power per dir
    ref_q = np.array([Q[best[d], d] for d in range(3)])
    Qa, PHIa = align_sign(Q, PHI, ref_q)
    cons_q = np.zeros((3, 2))
    cons_phi = np.zeros(3)
    for d in range(3):
        anchor = Qa[best[d], d]
        agree = np.array([np.hypot(*(Qa[p, d] - anchor)) <= Q_TOL_PX for p in range(len(tifs))])
        cons_q[d] = np.median(Qa[agree, d], axis=0)
        pool = agree & (MOD[:, d] >= MOD_FLOOR)
        if not pool.any():
            pool = agree
        cons_phi[d] = circ_mean(PHIa[pool, d])
    print("  consensus q (qy,qx)/|q|/phi:")
    for d in range(3):
        print(f"    d{d}: ({cons_q[d,0]:+7.2f},{cons_q[d,1]:+7.2f}) |q|={np.hypot(*cons_q[d]):.2f} phi={cons_phi[d]:+.4f}")

    # ---- Pass 2: per-power reconstruction with substitution ----
    recs = []
    for p, tif in enumerate(tifs):
        subbed = []
        q_use, phi_use = Qa[p].copy(), PHIa[p].copy()
        for d in range(3):
            qdist = float(np.hypot(*(Qa[p, d] - cons_q[d])))
            keep = (CONF[p, d] >= CONF_MIN) and (qdist <= Q_TOL_PX)
            if not keep:
                q_use[d], phi_use[d] = cons_q[d], cons_phi[d]
                subbed.append(d)
        if not (eta_changed or subbed):
            print(f"  {tif.stem[-12:]:12s} unchanged -> keep existing output")
            continue
        rescue_meta = {
            "eta": eta, "conf_min": CONF_MIN, "q_tol_px": Q_TOL_PX,
            "consensus_q_dy_dx": cons_q.tolist(),
            "consensus_phi_rad": cons_phi.tolist(),
            "raw_q_dy_dx": Q[p].tolist(),
            "raw_confidence": CONF[p].tolist(),
            "raw_modulation": MOD[p].tolist(),
            "eta_changed_from_first_batch": bool(eta_changed),
        }
        rec = reconstruct_and_save(tif, ds, eta, q_use, phi_use, subbed, rescue_meta)
        rec["_dataset"] = ds
        recs.append(rec)
        tag = f" [SUB dir {subbed}]" if subbed else ""
        print(f"  {tif.stem[-12:]:12s} reconstructed{tag}  SR max={rec['sr_image_stats']['max']:.0f}")
    return recs


def main() -> None:
    t0 = time.time()
    all_recs = []
    for ds in MULTI:
        all_recs.extend(process_dataset(ds))
    with open(OUT_ROOT / "_rescue_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_recs, f, indent=2)
    print(f"\nRescue done in {(time.time()-t0)/60:.1f} min. "
          f"{len(all_recs)} frames re-reconstructed.")
    print(f"Summary -> {OUT_ROOT / '_rescue_summary.json'}")


if __name__ == "__main__":
    main()
