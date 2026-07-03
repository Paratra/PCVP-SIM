"""Full tiled PCVP+CORA reconstruction of the magicScan large-FOV SIM dataset.

Pixel-superresolution SIM: dx=3.76um (sample plane) >> diffraction limit, so the
detection OTF is ~all-pass to Nyquist; fringes sit near Nyquist (|q|~233px@512,
3 dirs 60deg apart) and bring back the undersampled high frequencies (~1.9x).

Recipe (locked after the enhancement experiments):
  - GLOBAL q (sub-pixel, 3 dirs) shared by all tiles (physically fixed grating).
  - per-tile phase_mod estimates phi + modulation at the fixed q (handles the
    fringe-phase change with tile position + per-tile modulation strength).
  - CORA generalized Wiener (mu=1e-3, SNR-weights bands; weak dirs auto-suppressed).
  - notch the 3 +-q residual illumination carriers (kills the vertical stripes).
  - apodization (flat to orig-Nyquist, taper SR extension) x deconvolution sharpen
    + light unsharp -> strongest acceptable enhancement.
overlap-tile: read CORE+2*MARGIN, reconstruct, keep central CORE*2 (drops the
FFT edge ringing), hard-stitch on the 2x grid. Outputs are raw float32 (NO
per-tile 255-normalisation) so tile brightness is mutually consistent.
"""
import sys, os, json, time
[sys.path.insert(0,x) for x in ('.','dist/pcvp','scripts')]
import numpy as np, tifffile
from scipy import ndimage
from vpsim.cora_recon import cora_reconstruct
from vpsim.fft_utils import ifft2c, fft2c
from vpsim.phase_mod import build_phase_mod_context, estimate_phase_modulation_from_q

TIF   = 'result/magicScan_cell/cell-laser power 880.tif'
OUT   = 'result/magicScan_cell/recon'
CORE  = 512
MARGIN= 32
READ  = CORE + 2*MARGIN          # 576
QG    = np.array([[201.97,118.6],[-1.67,234.26],[-200.,119.]])  # global q @512-grid
DX, NA, LAM = 3.76e-6, 0.3, 515e-9
MU_REL = 1e-3
DECONV_RC_1024 = 150.0; DECONV_REG = 0.05
NOTCH_W = 6.0
UNSHARP_SIG, UNSHARP_AMT = 2.0, 0.5
SAVE_TILES = True
# REGION=None -> full FOV; else (y0,y1,x0,x1) sub-region for validation.
REGION = None   # full FOV

def tukey(RR, kmax, flat):
    a=np.ones(RR.shape); t=(RR>=flat)&(RR<=kmax)
    a[t]=0.5*(1+np.cos(np.pi*(RR[t]-flat)/max(kmax-flat,1.0))); a[RR>kmax]=0; return a

def recon_tile(blk9):
    """blk9: (9,READ,READ) floor-subtracted. Returns SR (2*READ,2*READ) raw float."""
    N=blk9.shape[1]; M=2*N
    q=QG*(N/512.0)
    meta=dict(H=N,W=N,dx=DX,NA_det=NA,NA_illum=NA,lambda_em=LAM,lambda_ex=LAM,n_angles=3,n_phases=3)
    ctx=build_phase_mod_context(blk9, meta)
    pm=estimate_phase_modulation_from_q(q, ctx)
    phi=np.nan_to_num(pm['phase_rad']); mod=np.nan_to_num(np.clip(pm['modulation'],0,None))
    _,it=cora_reconstruct(blk9, meta, q, pha_off_per_dir=phi, modulation_per_dir=mod,
                          mu_rel=MU_REL, return_intermediates=True)
    S=it['S']
    yy,xx=np.indices((M,M)); cy,cx=M//2,M//2; RR=np.hypot(yy-cy,xx-cx)
    qmax=float(np.max(np.linalg.norm(q,axis=1)))
    apo=tukey(RR, qmax+N/2.0, N/2.0)
    rc=DECONV_RC_1024*(M/1024.0); otfb=np.exp(-0.5*(RR/rc)**2); deconv=otfb/(otfb**2+DECONV_REG)
    S=S*apo*deconv
    for d in range(3):
        for s in (1,-1):
            dd=np.hypot(yy-(cy+s*q[d,0]), xx-(cx+s*q[d,1])); S=S*(1-np.exp(-0.5*(dd/NOTCH_W)**2))
    sr=np.clip(np.real(ifft2c(S)),0,None)
    g=ndimage.gaussian_filter(sr,UNSHARP_SIG*(M/1024.0))
    return np.clip(sr+UNSHARP_AMT*(sr-g),0,None).astype(np.float32), phi, mod

def main():
    os.makedirs(OUT, exist_ok=True); t0=time.time()
    for _try in range(6):
        try:
            arr=tifffile.memmap(TIF, mode='r'); break          # read-only: robust to OneDrive read-only locks
        except PermissionError:
            print(f'input locked (OneDrive sync?), retry {_try+1}/6 ...'); time.sleep(20)
    _,Hf,Wf=arr.shape
    FLOOR_G=float(np.percentile(np.asarray(arr[0][::4,::4]),1.0))  # GLOBAL floor (uniform across tiles -> no seam)
    print(f'global floor (1%) = {FLOOR_G:.1f}')
    if REGION is None: ry0,ry1,rx0,rx1=0,Hf,0,Wf
    else: ry0,ry1,rx0,rx1=REGION
    # core-tile origins covering the region, last tile snapped to the region edge
    def origins(a0,a1):
        o=list(range(a0, a1-CORE+1, CORE))
        if not o or o[-1]+CORE < a1: o.append(max(a0, a1-CORE))
        return o
    rows=origins(ry0,ry1); cols=origins(rx0,rx1)
    SRh=2*(rows[-1]+CORE-ry0); SRw=2*(cols[-1]+CORE-rx0)
    print(f'region y[{ry0}:{ry1}] x[{rx0}:{rx1}] -> {len(rows)}x{len(cols)}={len(rows)*len(cols)} core tiles; SR canvas {SRh}x{SRw}')
    SR=tifffile.memmap(f'{OUT}/stitched_SR.tif', shape=(SRh,SRw), dtype=np.float32, bigtiff=True); SR[:]=0
    WF=tifffile.memmap(f'{OUT}/stitched_WF.tif', shape=(SRh,SRw), dtype=np.float32, bigtiff=True); WF[:]=0
    summ=[]; n=0; ntot=len(rows)*len(cols)
    for ri,ry in enumerate(rows):
        for ci,rx in enumerate(cols):
            n+=1
            # read block (core + margin), reflect-pad at FOV borders
            y0,y1=ry-MARGIN, ry-MARGIN+READ; x0,x1=rx-MARGIN, rx-MARGIN+READ
            py0,py1=max(0,-y0),max(0,y1-Hf); px0,px1=max(0,-x0),max(0,x1-Wf)
            blk=np.asarray(arr[:, max(0,y0):min(Hf,y1), max(0,x0):min(Wf,x1)]).astype(np.float64)
            if py0 or py1 or px0 or px1:
                blk=np.pad(blk, ((0,0),(py0,py1),(px0,px1)), mode='reflect')
            st=np.maximum(blk-FLOOR_G,0.0)
            try:
                sr,phi,mod=recon_tile(st)
            except Exception as e:
                print(f'  tile {ri},{ci} FAILED: {e}'); continue
            # crop central CORE*2 from READ*2 (drop margin*2 each side)
            m2=MARGIN*2; srC=sr[m2:m2+2*CORE, m2:m2+2*CORE]
            wf=st[:, MARGIN:MARGIN+CORE, MARGIN:MARGIN+CORE].mean(0)
            wf2=np.kron(wf, np.ones((2,2))).astype(np.float32)   # nearest 2x for WF (cheap, aligned)
            oy,ox=2*(ry-ry0), 2*(rx-rx0)
            SR[oy:oy+2*CORE, ox:ox+2*CORE]=srC
            WF[oy:oy+2*CORE, ox:ox+2*CORE]=wf2
            if SAVE_TILES:
                td=f'{OUT}/tiles/r{ri:02d}_c{ci:02d}'; os.makedirs(td,exist_ok=True)
                tifffile.imwrite(f'{td}/SR.tif', srC)
                tifffile.imwrite(f'{td}/WF_2x.tif', wf2)
                json.dump({'core_origin_yx':[int(ry),int(rx)],'phi':phi.tolist(),'mod':mod.tolist()},
                          open(f'{td}/qc.json','w'),indent=1)
            summ.append({'r':ri,'c':ci,'y':int(ry),'x':int(rx),'mod':[round(float(m),3) for m in mod]})
            if n%10==0 or n==ntot: print(f'  [{n}/{ntot}] tile r{ri}c{ci} mod={np.round(mod,3)}  {time.time()-t0:.0f}s')
    SR.flush(); WF.flush()
    json.dump({'region':REGION,'core':CORE,'margin':MARGIN,'global_q':QG.tolist(),
               'recipe':'CORA mu1e-3 + notch w6 + deconv rc150@1024 r0.05 + unsharp; raw float32',
               'sr_shape':[SRh,SRw],'tiles':summ}, open(f'{OUT}/_stitch_summary.json','w'),indent=1)
    print(f'DONE {n} tiles in {(time.time()-t0)/60:.1f} min -> {OUT}/stitched_SR.tif ({SRh}x{SRw})')

if __name__=='__main__': main()
