"""Enhancement lab: iterate SR-strength variants on one magicScan block.
PCVP for q/phi/modulation; compare fusion/sharpening strategies; save process viz.
Edit the VARIANTS / params and re-run to iterate toward the strongest acceptable SR.
"""
import sys, os; [sys.path.insert(0,x) for x in ('.','dist/pcvp','scripts')]
import numpy as np, tifffile, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage
from pcvp import build_pupil, otf_from_pupil, demodulate_3dirs_3phases, estimate_pcvp
from vpsim.cora_recon import cora_reconstruct
from vpsim.recon import demodulate_three_phase_single_dir
from vpsim.fft_utils import ifft2c, fft2c

Y0BLK, X0BLK = 4800, 6000          # representative block (cells + strong modulation)
H2 = 1024
OUT = 'result/magicScan_cell/_enhance_lab'; os.makedirs(OUT, exist_ok=True)

yy, xx = np.indices((H2, H2)); CY, CX = H2//2, H2//2
RR = np.hypot(yy-CY, xx-CX)

def tukey(kmax, flat):
    a = np.ones((H2, H2)); t = (RR>=flat)&(RR<=kmax)
    a[t] = 0.5*(1+np.cos(np.pi*(RR[t]-flat)/max(kmax-flat,1))); a[RR>kmax]=0; return a
def embed(F):
    o=np.zeros((H2,H2),complex); h,w=F.shape; y=(H2-h)//2; x=(H2-w)//2; o[y:y+h,x:x+w]=F; return o
def shift(F,dy,dx):
    f=ifft2c(F); ph=np.exp(-1j*2*np.pi*(dy*yy/H2+dx*xx/H2)); return fft2c(f*ph)
def cmask(dy,dx,r=248): return (np.hypot(yy-(CY+dy),xx-(CX+dx))<r).astype(float)
def to_img(S): return np.clip(np.real(ifft2c(S)),0,None)
def norm(x): x=np.clip(np.real(x),0,None); return 255*x/(x.max()+1e-9)
def ups(img):
    F=fft2c(img); Fp=np.zeros((H2,H2),complex); h,w=img.shape; y=(H2-h)//2; x=(H2-w)//2; Fp[y:y+h,x:x+w]=F
    return np.real(ifft2c(Fp))*4

arr=tifffile.memmap('result/magicScan_cell/cell-laser power 880.tif')
sub=np.asarray(arr[:,Y0BLK:Y0BLK+512,X0BLK:X0BLK+512]).astype(np.float64)
st=np.maximum(sub-np.percentile(sub,1),0); b3=st.reshape(3,3,512,512)
meta=dict(H=512,W=512,dx=3.76e-6,NA_det=0.3,NA_illum=0.3,lambda_em=515e-9,lambda_ex=515e-9,eta=0.9,n_angles=3,n_phases=3)
P,_,_,_=build_pupil(512,512,3.76e-6,0.3,515e-9); OTF,_=otf_from_pupil(P)
bands,_=demodulate_3dirs_3phases(b3,assume_in_spatial=True)
q,qc=estimate_pcvp(bands,OTF,q_expected_px=235,q_band_px=12,top_k=3,annular_prior=True,
                   wiener_rel=1e-2,min_overlap_frac=0.1,require_negative_hessian=True)
q=np.asarray(q); phi=np.array([0.5*((np.angle(qc[d].alpha_plus)-np.angle(qc[d].alpha_minus)+np.pi)%(2*np.pi)-np.pi) for d in range(3)])
mod=np.array([abs(qc[d].alpha_plus)+abs(qc[d].alpha_minus) for d in range(3)])
qmax=float(np.max(np.linalg.norm(q,axis=1))); apo=tukey(qmax+256,256)
print('mod=',np.round(mod,3),'conf=',np.round([qc[d].confidence for d in range(3)],2))

def cora_S(mu):
    _,it=cora_reconstruct(st,meta,q,pha_off_per_dir=phi,modulation_per_dir=mod,mu_rel=mu,return_intermediates=True)
    return it['S']

# --- ROUND3: push strength, find the limit before noise dominates ---
S1=cora_S(1e-3); S05=cora_S(5e-4)
def sharp(S,rc,reg):
    otfb=np.exp(-0.5*(RR/rc)**2); return S*apo*otfb/(otfb**2+reg)
def unsharp(img,sig,amt):
    g=ndimage.gaussian_filter(np.real(img),sig); return np.real(img)+amt*(np.real(img)-g)
A=to_img(sharp(S1,150.,0.05))
variants=[
 ('WF 2x', ups(st.mean(0))),
 ('A: mu1e-3 dec150 r.05', A),
 ('B: mu1e-3 dec120 r.04', to_img(sharp(S1,120.,0.04))),
 ('C: mu5e-4 dec150 r.05', to_img(sharp(S05,150.,0.05))),
 ('D: A + unsharp', unsharp(A,2.0,1.0)),
]
# auto-zoom on brightest cell
wf=ups(st.mean(0)); sm=ndimage.uniform_filter(wf,50); zy,zx=np.unravel_index(np.argmax(sm),sm.shape)
zy=int(np.clip(zy-130,0,H2-260)); zx=int(np.clip(zx-130,0,H2-260)); h=260
fig,ax=plt.subplots(2,len(variants),figsize=(4.2*len(variants),8.6))
for j,(t,im) in enumerate(variants):
    z=norm(im)[zy:zy+h,zx:zx+h]
    ax[0,j].imshow(z,cmap='gray',vmax=np.percentile(z,99.6)); ax[0,j].set_title(t,fontsize=10); ax[0,j].axis('off')
    sp=np.log1p(np.abs(fft2c(norm(im)))); ax[1,j].imshow(sp,cmap='magma'); ax[1,j].axis('off')
plt.tight_layout(); plt.savefig(f'{OUT}/round3.png',dpi=88,bbox_inches='tight'); print('saved',f'{OUT}/round3.png')
