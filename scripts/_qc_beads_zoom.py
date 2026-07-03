"""Zoom QC: OTF central region & bead detail comparison."""
from pathlib import Path
import numpy as np, tifffile, matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "Beads_Data"
OUT  = PROJECT_ROOT / "result"

def power_tag(name: str) -> str:
    for tok in name.lower().replace("_", " ").replace("-", " ").split():
        if tok.endswith("mw") and tok[:-2].isdigit():
            return tok
    return "?"

raw_by_power = {power_tag(p.stem): p for p in DATA.glob("*.tif")}
dirs = sorted([p for p in OUT.iterdir()
               if p.is_dir() and not p.name.startswith("_")
               and power_tag(p.name) != "?"],
              key=lambda p: int(power_tag(p.name)[:-2]))

# === OTF zoom ===
fig, axes = plt.subplots(1, len(dirs), figsize=(4 * len(dirs), 4))
for ax, d in zip(axes, dirs):
    otf = tifffile.imread(str(d / "merged_SR_OTF.tif"))
    H, W = otf.shape
    cy, cx = H // 2, W // 2
    z = 200
    crop = otf[cy - z:cy + z, cx - z:cx + z]
    ax.imshow(np.log1p(crop), cmap="magma")
    ax.set_title(f"{power_tag(d.name)} merged OTF (log, ±{z}px)")
    ax.axis("off")
fig.tight_layout(); fig.savefig(OUT / "_qc_otf_zoom.png", dpi=120)

# === bead-zoom WF vs SR ===
crop_xy = (200, 220, 120)   # (y0_in_512, x0_in_512, size)
fig, axes = plt.subplots(2, len(dirs), figsize=(3.5 * len(dirs), 7))
for c, d in enumerate(dirs):
    pw = power_tag(d.name)
    raw = tifffile.imread(str(raw_by_power[pw])).astype(np.float64)
    wf = raw.mean(0)
    sr = tifffile.imread(str(d / "SR_image.tif"))  # 1024 x 1024
    y0, x0, s = crop_xy
    wf_c = wf[y0:y0 + s, x0:x0 + s]
    sr_c = sr[2*y0:2*(y0 + s), 2*x0:2*(x0 + s)]
    axes[0, c].imshow(wf_c, cmap="gray",
                      vmin=np.percentile(wf_c, 2), vmax=np.percentile(wf_c, 99.5))
    axes[0, c].set_title(f"{pw} WF zoom")
    axes[1, c].imshow(sr_c, cmap="gray",
                      vmin=np.percentile(sr_c, 2), vmax=np.percentile(sr_c, 99.5))
    axes[1, c].set_title(f"{pw} SR zoom")
    for a in (axes[0, c], axes[1, c]): a.axis("off")
fig.tight_layout(); fig.savefig(OUT / "_qc_bead_zoom.png", dpi=120)
print("wrote OTF zoom + bead zoom")
