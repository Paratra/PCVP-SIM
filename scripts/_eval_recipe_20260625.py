"""Evaluate one SR-enhancement recipe on representative 20260625 stacks.

Usage: python _eval_recipe_20260625.py <notch_w> <mu> <deconv_rc> <deconv_reg> <unsharp_amt>
  notch_w=0 -> no notch; deconv_rc=0 -> no deconv; unsharp_amt=0 -> no unsharp.
Prints a JSON line with objective metrics per sample + aggregate, and (if --render)
saves a comparison PNG. Reuses each stack's already-estimated q/phi/mod from its qc.json.
"""
import sys, os, json, glob
[sys.path.insert(0, x) for x in ('.', 'dist/pcvp', 'scripts')]
import numpy as np, tifffile
from scipy import ndimage
from vpsim.cora_recon import cora_reconstruct
from vpsim.fft_utils import ifft2c, fft2c
import reconstruct_beads_pcvp as R

NA, LAM, DX = 1.5, 520e-9, 72.2e-9
SAMPLES = [
    ('beads100', 'data/Nas_sim_cell_beads_20260625/20260625-122755_ygbeads-sp=0.31-p=100mW_.tif',
     'result/20260625/ygbeads/20260625-122755_ygbeads-sp=0.31-p=100mW_/qc.json', True),
    ('cell5_100', 'data/Nas_sim_cell_beads_20260625/20260625-134239_Msc cell5-sp=0.31-p=100mW_.tif',
     'result/20260625/Msc_cell5/20260625-134239_Msc cell5-sp=0.31-p=100mW_/qc.json', False),
    ('cell5_10', 'data/Nas_sim_cell_beads_20260625/20260625-134655_Msc cell5-sp=0.31-p=10mW_.tif',
     'result/20260625/Msc_cell5/20260625-134655_Msc cell5-sp=0.31-p=10mW_/qc.json', False),
]
H = 512; M = 2 * H
yy, xx = np.indices((M, M)); CY = CX = M // 2; RR = np.hypot(yy - CY, xx - CX)
DET = 2 * NA / LAM * DX * H              # 213 px detection cutoff on the 2x grid


def tukey(kmax, flat):
    a = np.ones((M, M)); t = (RR >= flat) & (RR <= kmax)
    a[t] = 0.5 * (1 + np.cos(np.pi * (RR[t] - flat) / max(kmax - flat, 1))); a[RR > kmax] = 0; return a


def recon(stack, q, phi, mod, notch_w, mu, drc, dreg, uamt):
    meta = dict(H=H, W=H, dx=DX, NA_det=NA, NA_illum=NA, lambda_em=LAM, lambda_ex=LAM, n_angles=3, n_phases=3)
    _, it = cora_reconstruct(stack, meta, q, pha_off_per_dir=phi, modulation_per_dir=mod,
                             mu_rel=mu, return_intermediates=True)
    S = it['S']
    qmax = float(np.max(np.linalg.norm(q, axis=1)))
    S = S * tukey(qmax + DET, DET)
    if drc > 0:
        otfb = np.exp(-0.5 * (RR / drc) ** 2); S = S * otfb / (otfb ** 2 + dreg)
    if notch_w > 0:
        for d in range(3):
            for s in (1, -1):
                dd = np.hypot(yy - (CY + s * q[d, 0]), xx - (CX + s * q[d, 1])); S = S * (1 - np.exp(-0.5 * (dd / notch_w) ** 2))
    sr = np.clip(np.real(ifft2c(S)), 0, None)
    if uamt > 0:
        g = ndimage.gaussian_filter(sr, 2.0); sr = np.clip(sr + uamt * (sr - g), 0, None)
    return sr


def metrics(sr, wf, q, is_beads):
    F = np.abs(fft2c(sr)); med = np.median(F[(RR > 30) & (RR < 300)])
    rq = np.mean([F[int(CY + s * q[d, 0]) - 1:int(CY + s * q[d, 0]) + 2,
                    int(CX + s * q[d, 1]) - 1:int(CX + s * q[d, 1]) + 2].max() / max(med, 1e-9)
                  for d in range(3) for s in (1, -1)])
    rr = RR.astype(int)
    ps = np.bincount(rr.ravel(), (F ** 2).ravel()) / np.maximum(np.bincount(rr.ravel()), 1)
    Fw = np.abs(fft2c(wf)); pw = np.bincount(rr.ravel(), (Fw ** 2).ravel()) / np.maximum(np.bincount(rr.ravel()), 1)
    band = slice(DET.__int__() + 7, DET.__int__() + 110)        # SR-extension band 220..323
    hf = float(np.sum(ps[band]) / (np.sum(pw[band]) + 1e-12))
    loc = ndimage.uniform_filter(sr, 25); by, bx = np.unravel_index(np.argmin(loc), loc.shape)
    by = int(np.clip(by - 40, 0, M - 80)); bx = int(np.clip(bx - 40, 0, M - 80))
    noise = float(sr[by:by + 80, bx:bx + 80].std() / (sr.mean() + 1e-9))
    fwhm = np.nan
    if is_beads:
        mx = ndimage.maximum_filter(sr, 15); pk = np.argwhere((sr == mx) & (sr > np.percentile(sr, 99.7)))
        fw = []
        for py, px in pk:
            if 8 < py < M - 8 and 8 < px < M - 8:
                pr = sr[py, px - 8:px + 9]; h = pr[8] / 2; ab = pr >= h
                if ab[8]:
                    l = 8
                    while l > 0 and ab[l]:
                        l -= 1
                    r = 8
                    while r < 16 and ab[r]:
                        r += 1
                    fw.append(r - l)
        fwhm = float(np.median(fw)) if fw else np.nan
    return dict(resid_q=round(rq, 1), hf_gain=round(hf, 2), noise=round(noise, 3),
                bead_fwhm=(round(fwhm, 2) if not np.isnan(fwhm) else None))


def main():
    a = sys.argv
    notch_w, mu, drc, dreg, uamt = float(a[1]), float(a[2]), float(a[3]), float(a[4]), float(a[5])
    render = '--render' in a
    out = {'recipe': dict(notch_w=notch_w, mu=mu, deconv_rc=drc, deconv_reg=dreg, unsharp=uamt), 'samples': {}}
    imgs = []
    for name, tifp, qcp, isb in SAMPLES:
        qc = json.load(open(qcp)); q = np.array(qc['q_dy_dx']); phi = np.array(qc['cora_phase_offsets_rad'])
        mod = np.array(qc['modulation_per_dir'])
        raw = tifffile.imread(tifp).astype(np.float64); st = np.maximum(raw - np.percentile(raw, 1), 0)
        wf = R.upsample_freq_zero_pad(raw.mean(0), 2)
        sr = recon(st, q, phi, mod, notch_w, mu, drc, dreg, uamt)
        out['samples'][name] = metrics(sr, wf, q, isb)
        imgs.append((name, sr))
    rq = np.mean([s['resid_q'] for s in out['samples'].values()])
    hf = np.mean([s['hf_gain'] for s in out['samples'].values()])
    nz = np.mean([s['noise'] for s in out['samples'].values()])
    out['agg'] = dict(resid_q=round(float(rq), 1), hf_gain=round(float(hf), 2), noise=round(float(nz), 3))
    if render:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(imgs), figsize=(6 * len(imgs), 6))
        for a2, (nm, sr) in zip(np.atleast_1d(ax), imgs):
            z = sr[312:712, 312:712]; a2.imshow(z, cmap='gray', vmax=np.percentile(z, 99.6)); a2.set_title(nm); a2.axis('off')
        tag = f"n{notch_w:.0f}_mu{mu:.0e}_d{drc:.0f}_{dreg}_u{uamt}"
        os.makedirs('result/20260625/_recipe_lab', exist_ok=True)
        plt.tight_layout(); plt.savefig(f'result/20260625/_recipe_lab/{tag}.png', dpi=80, bbox_inches='tight')
        out['png'] = f'result/20260625/_recipe_lab/{tag}.png'
    print(json.dumps(out))


if __name__ == '__main__':
    main()
