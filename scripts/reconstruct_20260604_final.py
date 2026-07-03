"""FINAL PCVP + CORA reconstruction of data/20260604 with the artifact fix.

Supersedes reconstruct_20260604.py + rescue_20260604.py. Writes the corrected
results into result/20260604/<dataset>/<tif_stem>/ (the artifact-laden first
pass is preserved in result/20260604backup/).

The fix (see vpsim/cora_recon.py): the demodulated sidebands carry the
modulation factor c=m/2 which the original CORA fusion did not divide out, so
the SR-extension bands were mis-weighted -> a hexagonal honeycomb mesh + ringing
(the "many artifacts"). We now use the generalized Wiener filter that weights
each band's OTF by its modulation amplitude c_e (cora_reconstruct
``modulation_per_dir=``), which makes the merged spectrum roll off smoothly
across the detection cutoff. Apodisation is a Tukey window that is flat to the
detection cutoff and cosine-tapers only the SR extension (preserves
conventional-band resolution, removes the SR-edge ringing).

Everything else is unchanged from the validated pipeline:
  - per-dataset eta (beads_1=0.22 from its sp=0.22; rest 0.30),
  - cross-power consensus substitution for failed/weak (power,dir) frames
    (same pattern as reconstruct_beads6pix_zstack.py),
  - same 15-file reference output format + qc.json.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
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

ETA = {"beads_1": 0.22}
ETA_DEFAULT = 0.30
Q_BAND_PX = 20.0
MU_REL = 3e-2                 # Wiener reg for the c_e (generalized) fusion;
                              # 3e-2 suppresses SR-band noise mottle in flat
                              # regions with no measurable loss of bead FWHM
                              # (verified: 8.0px @ mu=1e-2..5e-2 vs 10px widefield)
SUPPORT_THRESH_REL = 1e-4
MOD_FLOOR = 0.03              # c_e floor so a dead band can't divide to nonsense

# Cross-power consensus thresholds (same as the rescue pass)
CONF_MIN = 0.50
Q_TOL_PX = 6.0

MULTI = ["beads_1", "beads_2", "cell_1", "cell_2", "cell_3", "cell_4"]
SINGLE = ["other_cells"]


# --------------------------------------------------------------------------- #
def circ_mean(a: np.ndarray) -> float:
    a = np.asarray(a, float)
    return 0.0 if a.size == 0 else float(np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a))))


def _radial(shape):
    H, W = shape; cy, cx = H // 2, W // 2
    yy, xx = np.indices((H, W)); return np.hypot(yy - cy, xx - cx)


def tukey_apod(shape, kmax: float, flat_to: float) -> np.ndarray:
    """1 for r<=flat_to, cosine taper flat_to..kmax, 0 beyond.

    ``flat_to`` = detection-OTF cutoff radius -> conventional-band amplitude is
    untouched; only the SR extension (flat_to..kmax) is tapered, killing the
    SR-edge ringing without sacrificing resolution.
    """
    r = _radial(shape)
    a = np.ones(shape, dtype=np.float64)
    flat_to = float(min(flat_to, kmax - 1.0))
    t = (r >= flat_to) & (r <= kmax)
    a[t] = 0.5 * (1.0 + np.cos(np.pi * (r[t] - flat_to) / (kmax - flat_to)))
    a[r > kmax] = 0.0
    return a


def load_floor_subtracted(tif: Path):
    raw = tifffile.imread(str(tif)).astype(np.float64)
    floor = float(np.percentile(raw, 1.0))
    return raw, np.maximum(raw - floor, 0.0), floor


def estimate_power(tif: Path, eta: float):
    """PCVP for one stack. Returns q(3,2), phi(3), mod(3), conf(3)."""
    raw, stack, _ = load_floor_subtracted(tif)
    meta = R.build_meta({"NA": 1.5, "Lambda": 515.0, "dx": 72.2,
                         "illumination_factor": eta}, raw.shape[1], raw.shape[2])
    q, qc, _ = R.estimate_q_with_qc(stack, meta, q_band_px=Q_BAND_PX)
    phi, mod = R.pcvp_phase_modulation_per_dir(qc)
    conf = np.array([qc[d].confidence for d in range(3)], dtype=np.float64)
    return np.asarray(q, np.float64), np.asarray(phi, np.float64), np.asarray(mod, np.float64), conf


def align_sign(Q, PHI, ref_q):
    Qa, PHIa = Q.copy(), PHI.copy()
    P, D, _ = Q.shape
    for d in range(D):
        for p in range(P):
            if float(np.dot(Qa[p, d], ref_q[d])) < 0.0:
                Qa[p, d] *= -1.0
                PHIa[p, d] *= -1.0
    return Qa, PHIa


def reconstruct_and_save(tif: Path, ds: str, eta: float, q_use, phi_use, mod_use,
                         subbed, rescue_meta) -> dict:
    """CORA (generalized Wiener, c_e) + Tukey apodisation + 15-file output."""
    stem = tif.stem
    out_dir = OUT_ROOT / ds / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    raw, stack, floor = load_floor_subtracted(tif)
    H, W = raw.shape[1], raw.shape[2]
    meta = R.build_meta({"NA": 1.5, "Lambda": 515.0, "dx": 72.2,
                         "illumination_factor": eta}, H, W)
    q_use = np.asarray(q_use, np.float64)
    phi_use = np.asarray(phi_use, np.float64)
    mod_use = np.clip(np.asarray(mod_use, np.float64), MOD_FLOOR, None)

    # ---- CORA with modulation-weighted (generalized) Wiener fusion ----
    _, inter = cora_reconstruct(
        stack, meta, q_use, pha_off_per_dir=phi_use.copy(),
        modulation_per_dir=mod_use, mu_rel=MU_REL,
        support_thresh_rel=SUPPORT_THRESH_REL, return_intermediates=True,
    )
    # Tukey apodisation: flat to detection cutoff, taper only the SR extension.
    det_cut = 2.0 * meta["NA_det"] / meta["lambda_em"] * meta["dx"] * meta["H"]
    q_max = float(np.max(np.linalg.norm(q_use, axis=1)))
    kmax = q_max + det_cut
    apo = tukey_apod((2 * H, 2 * H), kmax, det_cut)
    S_apo = inter["S"] * apo
    sr_img = np.real(ifft2c(S_apo))
    sr_img = np.where(sr_img < 0.0, 0.0, sr_img)
    mx = float(sr_img.max())
    if mx > 0:
        sr_img = 255.0 * sr_img / mx
    sr_img = np.ascontiguousarray(sr_img, np.float64)
    merged_otf = np.ascontiguousarray(inter["sup"], np.float64)
    sr_spec_mag = np.abs(S_apo).astype(np.float32)

    wf = raw.mean(axis=0)
    wf_2x = R.upsample_freq_zero_pad(wf, scale=2)

    R.write_tif(out_dir / "SR_image.tif", sr_img)
    R.write_tif(out_dir / "merged_SR_OTF.tif", merged_otf)
    R.write_tif(out_dir / "SR_spectrum_premIFFT_log_mag.tif", np.log1p(sr_spec_mag))
    R.write_tif(out_dir / "widefield.tif", wf)
    R.write_tif(out_dir / "widefield_upsampled_2x.tif", wf_2x)
    R.save_pcvp_score_maps(stack, meta, q_use, out_dir, crop_px=None,
                           show_legend=("100mw" in tif.stem.lower()))

    radii = [float(np.hypot(*q_use[d])) for d in range(3)]
    qc_text = {
        "dataset": stem, "file": tif.name,
        "raw_floor_subtracted": floor, "raw_peak": float(raw.max()),
        "meta": {k: (float(v) if isinstance(v, float) else v) for k, v in meta.items()},
        "method": "cora_generalized_wiener_ce",
        "fusion": "S = sum_e conj(c_e H_e) Y_e / (sum_e |c_e H_e|^2 + w^2); c_0=1, c_pm=m/2",
        "apodisation": "tukey: flat to detection cutoff, cosine taper SR extension",
        "mu_rel": MU_REL, "support_thresh_rel": SUPPORT_THRESH_REL,
        "q_band_px": Q_BAND_PX,
        "cora_phase_offsets_rad": phi_use.tolist(),
        "modulation_per_dir": mod_use.tolist(),
        "q_dy_dx": q_use.tolist(), "q_radii_px": radii,
        "rescue": rescue_meta | {"substituted_dirs": subbed},
        "per_dir": {int(d): {"q_dy": float(q_use[d, 0]), "q_dx": float(q_use[d, 1]),
                             "phase_used_rad": float(phi_use[d]),
                             "modulation_used": float(mod_use[d]),
                             "substituted": bool(d in subbed)} for d in range(3)},
        "sr_image_stats": {"shape": list(sr_img.shape), "min": float(sr_img.min()),
                           "max": float(sr_img.max()), "mean": float(sr_img.mean())},
        "merged_otf_stats": {"max": float(merged_otf.max())},
    }
    with open(out_dir / "qc.json", "w", encoding="utf-8") as f:
        json.dump(qc_text, f, indent=2)
    return qc_text


def process_multi(ds: str) -> list:
    eta = ETA.get(ds, ETA_DEFAULT)
    tifs = sorted((DATA_ROOT / ds).glob("*.tif"))
    print(f"\n=== {ds} (eta={eta}, {len(tifs)} powers) ===")
    nP = len(tifs)
    Q = np.zeros((nP, 3, 2)); PHI = np.zeros((nP, 3)); MOD = np.zeros((nP, 3)); CONF = np.zeros((nP, 3))
    for p, tif in enumerate(tifs):
        Q[p], PHI[p], MOD[p], CONF[p] = estimate_power(tif, eta)
        print(f"  {tif.stem[-12:]:12s} " + " ".join(
            f"d{d}:|q|={np.hypot(*Q[p,d]):4.0f} c={CONF[p,d]:.2f} m={MOD[p,d]:.2f}" for d in range(3)))

    # cluster-median consensus anchored on the most reliable power per dir
    best = np.argmax(CONF * 1000.0 + MOD, axis=0)
    ref_q = np.array([Q[best[d], d] for d in range(3)])
    Qa, PHIa = align_sign(Q, PHI, ref_q)
    cons_q = np.zeros((3, 2)); cons_phi = np.zeros(3); cons_mod = np.zeros(3)
    for d in range(3):
        anchor = Qa[best[d], d]
        agree = np.array([np.hypot(*(Qa[p, d] - anchor)) <= Q_TOL_PX for p in range(nP)])
        cons_q[d] = np.median(Qa[agree, d], axis=0)
        pool = agree & (MOD[:, d] >= MOD_FLOOR)
        if not pool.any():
            pool = agree
        cons_phi[d] = circ_mean(PHIa[pool, d])
        cons_mod[d] = float(np.median(MOD[pool, d])) if pool.any() else float(np.median(MOD[:, d]))

    recs = []
    for p, tif in enumerate(tifs):
        q_use, phi_use, mod_use = Qa[p].copy(), PHIa[p].copy(), MOD[p].copy()
        subbed = []
        for d in range(3):
            qdist = float(np.hypot(*(Qa[p, d] - cons_q[d])))
            if (CONF[p, d] < CONF_MIN) or (qdist > Q_TOL_PX):
                q_use[d], phi_use[d] = cons_q[d], cons_phi[d]
                # keep this power's own (low) modulation -> don't over-boost weak SR
                mod_use[d] = min(MOD[p, d], cons_mod[d])
                subbed.append(d)
        rescue_meta = {"eta": eta, "conf_min": CONF_MIN, "q_tol_px": Q_TOL_PX,
                       "consensus_q_dy_dx": cons_q.tolist(),
                       "consensus_phi_rad": cons_phi.tolist(),
                       "consensus_mod": cons_mod.tolist(),
                       "raw_q_dy_dx": Q[p].tolist(), "raw_confidence": CONF[p].tolist(),
                       "raw_modulation": MOD[p].tolist()}
        rec = reconstruct_and_save(tif, ds, eta, q_use, phi_use, mod_use, subbed, rescue_meta)
        rec["_dataset"] = ds
        recs.append(rec)
        print(f"    -> {tif.stem[-12:]:12s} SR max={rec['sr_image_stats']['max']:.0f}"
              + (f"  [SUB dir {subbed}]" if subbed else ""))
    return recs


def process_single(ds: str) -> list:
    eta = ETA_DEFAULT
    tifs = sorted((DATA_ROOT / ds).glob("*.tif"))
    print(f"\n=== {ds} (eta={eta}, {len(tifs)} independent stacks) ===")
    recs = []
    for tif in tifs:
        q, phi, mod, conf = estimate_power(tif, eta)
        rescue_meta = {"eta": eta, "raw_confidence": conf.tolist(),
                       "raw_modulation": mod.tolist(), "single_stack": True}
        rec = reconstruct_and_save(tif, ds, eta, q, phi, mod, [], rescue_meta)
        rec["_dataset"] = ds
        recs.append(rec)
        print(f"  {tif.stem[-20:]:20s} |q|={[round(float(np.hypot(*q[d])),1) for d in range(3)]} "
              f"conf={[round(float(c),2) for c in conf]} SR max={rec['sr_image_stats']['max']:.0f}")
    return recs


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    all_recs = []
    for ds in MULTI:
        try:
            all_recs.extend(process_multi(ds))
        except Exception as exc:  # noqa: BLE001
            print(f"!! {ds} FAILED: {exc}"); traceback.print_exc()
    for ds in SINGLE:
        try:
            all_recs.extend(process_single(ds))
        except Exception as exc:  # noqa: BLE001
            print(f"!! {ds} FAILED: {exc}"); traceback.print_exc()
    with open(OUT_ROOT / "_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_recs, f, indent=2)
    print(f"\nDONE in {(time.time()-t0)/60:.1f} min. {len(all_recs)} stacks reconstructed -> {OUT_ROOT}")


if __name__ == "__main__":
    main()
