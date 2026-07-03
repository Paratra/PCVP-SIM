import sys
from pathlib import Path
import numpy as np, tifffile
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT=Path.cwd()
od=ROOT/"result"/"20260528-152538_beads6pix_pcvp_cora"
sr=tifffile.imread(str(od/"SR_stack.tif"))
wf=tifffile.imread(str(od/"widefield_2x_stack.tif"))
wfn=tifffile.imread(str(od/"widefield_native_stack.tif"))
print("SR",sr.shape,"wf2x",wf.shape,"wfn",wfn.shape)
# check freq-upsample preserved mean (should be ~equal to native mean)
for z in [0,5,10]:
    print(f"z={z}: wf_native mean={wfn[z].mean():.1f}  wf2x mean={wf[z].mean():.1f}  (ratio {wf[z].mean()/wfn[z].mean():.4f})")
zs=[0,3,5,8,10]
fig,ax=plt.subplots(2,len(zs),figsize=(3.0*len(zs),6.2))
for j,z in enumerate(zs):
    ax[0,j].imshow(wf[z],cmap="gray"); ax[0,j].set_title(f"WF 2x z={z}",fontsize=9)
    ax[1,j].imshow(sr[z],cmap="gray"); ax[1,j].set_title(f"CORA SR z={z}"+(" *" if z in(2,3) else ""),fontsize=9)
    for a in (ax[0,j],ax[1,j]): a.set_xticks([]); a.set_yticks([])
fig.suptitle("beads_6pix: widefield(2x freq-padded) vs PCVP+CORA SR   (* = dir0 consensus-substituted)",fontsize=11)
fig.tight_layout(rect=(0,0,1,0.96))
fig.savefig(str(od/"_qc_montage.png"),dpi=140,bbox_inches="tight")
print("saved",od/"_qc_montage.png")
