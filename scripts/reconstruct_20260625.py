"""PCVP + CORA reconstruction of data/Nas_sim_cell_beads_20260625.

Same validated pipeline as reconstruct_20260604_final.py (generalized-Wiener
c_e CORA fusion + Tukey apodisation + cross-power consensus + 15-file output),
adapted to this dataset:
  - FLAT folder; sample/power parsed from the filename
    (`..._<ygbeads|Msc cellN>-sp=0.31-p=<power>mW_.tif`).
  - 13 samples: ygbeads (beads) + Msc cell1..cell12, each at 10/25/50/75/100 mW
    (a few duplicate acquisitions; cell12 only 100 mW).
  - optics: NA=1.5, dx=72.2nm, **lambda=520nm**, **eta=0.55** (data-driven:
    beads' true |q|≈118px ⇒ q/fc=0.55 ⇒ resolution gain 1.55×; the filename
    `sp=0.31` is NOT eta here). PCVP locks all 3 dirs at conf=1.0 with this eta.
  - NOT magicScan's aggressive notch/deconv/unsharp (this is normal diffraction
    SIM, no residual-carrier stripes).
Output: result/20260625/<sample>/<tif_stem>/{SR_image.tif, ..., qc.json}.
"""
from __future__ import annotations
import json, sys, time, re, glob, traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import reconstruct_beads_pcvp as R  # noqa: E402
from vpsim.cora_recon import cora_reconstruct  # noqa: E402
from vpsim.fft_utils import ifft2c  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "data" / "Nas_sim_cell_beads_20260625"
OUT_ROOT = PROJECT_ROOT / "result" / "20260625"

NA, LAMBDA_NM, DX_NM = 1.5, 520.0, 72.2
ETA = 0.55                    # data-driven (beads |q|≈118px, gain 1.55×)
Q_BAND_PX = 30.0              # covers the 105–118px spread of the 3 dirs
MU_REL = 3e-2
SUPPORT_THRESH_REL = 1e-4
MOD_FLOOR = 0.03
CONF_MIN = 0.50
Q_TOL_PX = 8.0


def circ_mean(a):
    a = np.asarray(a, float)
    return 0.0 if a.size == 0 else float(np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a))))

def _radial(shape):
    H, W = shape; cy, cx = H // 2, W // 2; yy, xx = np.indices((H, W)); return np.hypot(yy - cy, xx - cx)

def tukey_apod(shape, kmax, flat_to):
    r = _radial(shape); a = np.ones(shape, np.float64); flat_to = float(min(flat_to, kmax - 1.0))
    t = (r >= flat_to) & (r <= kmax); a[t] = 0.5 * (1 + np.cos(np.pi * (r[t] - flat_to) / (kmax - flat_to))); a[r > kmax] = 0
    return a

def load_floor_subtracted(tif):
    raw = tifffile.imread(str(tif)).astype(np.float64)
    floor = float(np.percentile(raw, 1.0))
    return raw, np.maximum(raw - floor, 0.0), floor

def _meta(H, W):
    return R.build_meta({"NA": NA, "Lambda": LAMBDA_NM, "dx": DX_NM, "illumination_factor": ETA}, H, W)

def estimate_power(tif):
    raw, stack, _ = load_floor_subtracted(tif)
    meta = _meta(raw.shape[1], raw.shape[2])
    q, qc, _ = R.estimate_q_with_qc(stack, meta, q_band_px=Q_BAND_PX)
    phi, mod = R.pcvp_phase_modulation_per_dir(qc)
    conf = np.array([qc[d].confidence for d in range(3)], np.float64)
    return np.asarray(q, np.float64), np.asarray(phi, np.float64), np.asarray(mod, np.float64), conf

def align_sign(Q, PHI, ref_q):
    Qa, PHIa = Q.copy(), PHI.copy()
    for d in range(Q.shape[1]):
        for p in range(Q.shape[0]):
            if float(np.dot(Qa[p, d], ref_q[d])) < 0.0:
                Qa[p, d] *= -1.0; PHIa[p, d] *= -1.0
    return Qa, PHIa

def reconstruct_and_save(tif, sample, q_use, phi_use, mod_use, subbed, rescue_meta):
    stem = tif.stem; out_dir = OUT_ROOT / sample / stem; out_dir.mkdir(parents=True, exist_ok=True)
    raw, stack, floor = load_floor_subtracted(tif); H, W = raw.shape[1], raw.shape[2]
    meta = _meta(H, W)
    q_use = np.asarray(q_use, np.float64); phi_use = np.asarray(phi_use, np.float64)
    mod_use = np.clip(np.asarray(mod_use, np.float64), MOD_FLOOR, None)
    _, inter = cora_reconstruct(stack, meta, q_use, pha_off_per_dir=phi_use.copy(),
                                modulation_per_dir=mod_use, mu_rel=MU_REL,
                                support_thresh_rel=SUPPORT_THRESH_REL, return_intermediates=True)
    det_cut = 2.0 * meta["NA_det"] / meta["lambda_em"] * meta["dx"] * meta["H"]
    kmax = float(np.max(np.linalg.norm(q_use, axis=1))) + det_cut
    apo = tukey_apod((2 * H, 2 * H), kmax, det_cut)
    S_apo = inter["S"] * apo
    sr = np.real(ifft2c(S_apo)); sr = np.where(sr < 0, 0, sr); mx = float(sr.max())
    if mx > 0: sr = 255.0 * sr / mx
    sr = np.ascontiguousarray(sr, np.float64)
    merged_otf = np.ascontiguousarray(inter["sup"], np.float64)
    wf = raw.mean(axis=0); wf_2x = R.upsample_freq_zero_pad(wf, scale=2)
    R.write_tif(out_dir / "SR_image.tif", sr)
    R.write_tif(out_dir / "merged_SR_OTF.tif", merged_otf)
    R.write_tif(out_dir / "SR_spectrum_premIFFT_log_mag.tif", np.log1p(np.abs(S_apo).astype(np.float32)))
    R.write_tif(out_dir / "widefield.tif", wf)
    R.write_tif(out_dir / "widefield_upsampled_2x.tif", wf_2x)
    R.save_pcvp_score_maps(stack, meta, q_use, out_dir, crop_px=None,
                           show_legend=("100mw" in tif.stem.lower()))
    radii = [float(np.hypot(*q_use[d])) for d in range(3)]
    qc_text = {
        "dataset": stem, "sample": sample, "file": tif.name,
        "raw_floor_subtracted": floor, "raw_peak": float(raw.max()),
        "meta": {k: (float(v) if isinstance(v, float) else v) for k, v in meta.items()},
        "method": "cora_generalized_wiener_ce", "mu_rel": MU_REL, "q_band_px": Q_BAND_PX,
        "cora_phase_offsets_rad": phi_use.tolist(), "modulation_per_dir": mod_use.tolist(),
        "q_dy_dx": q_use.tolist(), "q_radii_px": radii,
        "rescue": rescue_meta | {"substituted_dirs": subbed},
        "per_dir": {int(d): {"q_dy": float(q_use[d, 0]), "q_dx": float(q_use[d, 1]),
                             "phase_used_rad": float(phi_use[d]), "modulation_used": float(mod_use[d]),
                             "substituted": bool(d in subbed)} for d in range(3)},
        "sr_image_stats": {"shape": list(sr.shape), "min": float(sr.min()), "max": float(sr.max()),
                           "mean": float(sr.mean())},
    }
    json.dump(qc_text, open(out_dir / "qc.json", "w", encoding="utf-8"), indent=2)
    return qc_text

def process_sample(sample, tifs):
    print(f"\n=== {sample} (eta={ETA}, {len(tifs)} stacks) ===")
    nP = len(tifs)
    Q = np.zeros((nP, 3, 2)); PHI = np.zeros((nP, 3)); MOD = np.zeros((nP, 3)); CONF = np.zeros((nP, 3))
    for p, tif in enumerate(tifs):
        Q[p], PHI[p], MOD[p], CONF[p] = estimate_power(tif)
        print(f"  {tif.stem[-10:]:10s} " + " ".join(
            f"d{d}:|q|={np.hypot(*Q[p,d]):4.0f} c={CONF[p,d]:.2f} m={MOD[p,d]:.2f}" for d in range(3)))
    best = np.argmax(CONF * 1000.0 + MOD, axis=0)
    ref_q = np.array([Q[best[d], d] for d in range(3)])
    Qa, PHIa = align_sign(Q, PHI, ref_q)
    cons_q = np.zeros((3, 2)); cons_phi = np.zeros(3); cons_mod = np.zeros(3)
    for d in range(3):
        anchor = Qa[best[d], d]
        agree = np.array([np.hypot(*(Qa[p, d] - anchor)) <= Q_TOL_PX for p in range(nP)])
        cons_q[d] = np.median(Qa[agree, d], axis=0)
        pool = agree & (MOD[:, d] >= MOD_FLOOR); pool = pool if pool.any() else agree
        cons_phi[d] = circ_mean(PHIa[pool, d])
        cons_mod[d] = float(np.median(MOD[pool, d])) if pool.any() else float(np.median(MOD[:, d]))
    recs = []
    for p, tif in enumerate(tifs):
        q_use, phi_use, mod_use = Qa[p].copy(), PHIa[p].copy(), MOD[p].copy(); subbed = []
        for d in range(3):
            if (CONF[p, d] < CONF_MIN) or (np.hypot(*(Qa[p, d] - cons_q[d])) > Q_TOL_PX):
                q_use[d], phi_use[d] = cons_q[d], cons_phi[d]; mod_use[d] = min(MOD[p, d], cons_mod[d]); subbed.append(d)
        rm = {"eta": ETA, "consensus_q_dy_dx": cons_q.tolist(), "consensus_phi_rad": cons_phi.tolist(),
              "raw_q_dy_dx": Q[p].tolist(), "raw_confidence": CONF[p].tolist(), "raw_modulation": MOD[p].tolist()}
        rec = reconstruct_and_save(tif, sample, q_use, phi_use, mod_use, subbed, rm); rec["_sample"] = sample
        recs.append(rec)
        print(f"    -> {tif.stem[-10:]:10s} SR max={rec['sr_image_stats']['max']:.0f}" + (f"  [SUB {subbed}]" if subbed else ""))
    return recs

def parse_samples():
    groups = defaultdict(list)
    for t in sorted(glob.glob(str(DATA_ROOT / "*.tif"))):
        m = re.search(r"_(ygbeads|Msc cell\d+)-sp=[\d.]+-p=(\d+)mW", Path(t).name)
        if m: groups[m.group(1)].append((int(m.group(2)), Path(t)))
    out = {}
    for s, lst in groups.items():
        lst.sort(key=lambda x: x[0]); out[s.replace(" ", "_")] = [t for _, t in lst]
    return out

def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True); t0 = time.time(); all_recs = []
    samples = parse_samples()
    print(f"{sum(len(v) for v in samples.values())} stacks in {len(samples)} samples")
    for sample in sorted(samples, key=lambda s: (s != "ygbeads", s)):
        try:
            all_recs.extend(process_sample(sample, samples[sample]))
        except Exception as exc:  # noqa: BLE001
            print(f"!! {sample} FAILED: {exc}"); traceback.print_exc()
    json.dump(all_recs, open(OUT_ROOT / "_summary.json", "w", encoding="utf-8"), indent=2)
    print(f"\nDONE in {(time.time()-t0)/60:.1f} min. {len(all_recs)} stacks -> {OUT_ROOT}")

if __name__ == "__main__":
    main()
